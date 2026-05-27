"""
文本分区索引器 — 分区管理 + 文档分块 + 向量索引构建

职责:
1. 管理文本分区 (PartitionInfo)
2. 将原始文档按 chunk_size 分块并归属到分区
3. 为每个分区构建独立的向量索引 (基于 sentence-transformers)
4. 持久化 / 加载索引
"""
from __future__ import annotations

import json
import os
import logging
from typing import Any

import numpy as np

from total_qa.config import IndexerConfig
from total_qa.models.document import Document, DocumentChunk, PartitionInfo

logger = logging.getLogger(__name__)


class PartitionIndexer:
    """文本分区索引器"""

    def __init__(self, config: IndexerConfig | None = None):
        self.config = config or IndexerConfig()
        self.partitions: dict[str, PartitionInfo] = {}       # partition_id → PartitionInfo
        self.documents: dict[str, Document] = {}             # doc_id → Document
        self.chunks: dict[str, DocumentChunk] = {}           # chunk_id → DocumentChunk
        # 每个分区的 chunk 索引: partition_id → [chunk_id, ...]
        self.partition_chunks: dict[str, list[str]] = {}
        # 向量索引: partition_id → np.ndarray (n_chunks, dim)
        self.partition_embeddings: dict[str, np.ndarray] = {}
        self._embedder = None

    # ---- 分区管理 ----

    def add_partition(self, partition: PartitionInfo) -> None:
        """添加一个文本分区"""
        self.partitions[partition.partition_id] = partition
        if partition.partition_id not in self.partition_chunks:
            self.partition_chunks[partition.partition_id] = []
        logger.info(f"添加分区: {partition.name} (id={partition.partition_id})")

    def add_partition_by_name(self, name: str, description: str = "") -> PartitionInfo:
        """按名称添加分区（自动生成 ID）"""
        # 检查是否已存在同名分区
        for p in self.partitions.values():
            if p.name == name:
                return p
        partition = PartitionInfo(name=name, description=description)
        self.add_partition(partition)
        return partition

    def get_partition_by_name(self, name: str) -> PartitionInfo | None:
        """按名称查找分区"""
        for p in self.partitions.values():
            if p.name == name:
                return p
        return None

    # ---- 文档管理 ----

    def add_document(self, doc: Document) -> None:
        """添加文档并自动分块"""
        # 确保分区存在
        if doc.partition_id and doc.partition_id not in self.partitions:
            logger.warning(f"文档 {doc.doc_id} 引用的分区 {doc.partition_id} 不存在，请先添加分区")

        # 分块
        chunks = self._split_document(doc)
        doc.chunks = chunks
        self.documents[doc.doc_id] = doc

        # 索引分块
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = chunk
            if doc.partition_id:
                self.partition_chunks.setdefault(doc.partition_id, []).append(chunk.chunk_id)

        logger.info(
            f"添加文档: {doc.title or doc.doc_id} "
            f"(分区={doc.partition_id}, 分块数={len(chunks)})"
        )

    def _split_document(self, doc: Document) -> list[DocumentChunk]:
        """将文档按 chunk_size 分块，带 overlap"""
        text = doc.content
        chunk_size = self.config.chunk_size
        overlap = self.config.chunk_overlap
        chunks = []

        start = 0
        step_idx = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk = DocumentChunk(
                    doc_id=doc.doc_id,
                    partition_id=doc.partition_id,
                    content=chunk_text,
                    metadata={"start_char": start, "end_char": end, "step": step_idx},
                )
                chunks.append(chunk)
                step_idx += 1
            start += chunk_size - overlap

        return chunks

    # ---- 向量索引构建 ----

    def _get_embedder(self):
        """懒加载 embedding 模型"""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer(self.config.embedding_model)
                logger.info(f"加载 embedding 模型: {self.config.embedding_model}")
            except ImportError:
                logger.warning(
                    "sentence-transformers 未安装，将使用简单的 TF-IDF 检索。"
                    "安装方式: pip install sentence-transformers"
                )
                self._embedder = None
        return self._embedder

    def build_index(self) -> None:
        """为所有分区构建向量索引"""
        embedder = self._get_embedder()

        for pid, chunk_ids in self.partition_chunks.items():
            if not chunk_ids:
                continue
            texts = [self.chunks[cid].content for cid in chunk_ids if cid in self.chunks]
            if not texts:
                continue

            if embedder is not None:
                embeddings = embedder.encode(texts, show_progress_bar=False)
                self.partition_embeddings[pid] = np.array(embeddings)
            else:
                # fallback: 不构建向量索引，后续检索走关键词
                self.partition_embeddings[pid] = np.array([])

            logger.info(
                f"分区 '{self.partitions[pid].name}' 索引构建完成: "
                f"{len(texts)} 个分块"
            )

    # ---- 持久化 ----

    def save(self, directory: str) -> None:
        """持久化索引到目录"""
        os.makedirs(directory, exist_ok=True)

        # 保存分区信息
        partitions_data = {pid: p.to_dict() for pid, p in self.partitions.items()}
        with open(os.path.join(directory, "partitions.json"), "w", encoding="utf-8") as f:
            json.dump(partitions_data, f, ensure_ascii=False, indent=2)

        # 保存文档摘要
        docs_data = {did: d.to_dict() for did, d in self.documents.items()}
        with open(os.path.join(directory, "documents.json"), "w", encoding="utf-8") as f:
            json.dump(docs_data, f, ensure_ascii=False, indent=2)

        # 保存分块内容
        chunks_data = {cid: c.to_dict() for cid, c in self.chunks.items()}
        with open(os.path.join(directory, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)

        # 保存向量索引
        for pid, emb in self.partition_embeddings.items():
            if emb.size > 0:
                np.save(os.path.join(directory, f"emb_{pid}.npy"), emb)

        logger.info(f"索引已保存到: {directory}")

    def load(self, directory: str) -> None:
        """从目录加载索引"""
        # 加载分区
        path = os.path.join(directory, "partitions.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for pid, pd in data.items():
                self.partitions[pid] = PartitionInfo.from_dict(pd)
                self.partition_chunks.setdefault(pid, [])

        # 加载分块
        path = os.path.join(directory, "chunks.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for cid, cd in data.items():
                chunk = DocumentChunk(
                    chunk_id=cid,
                    doc_id=cd.get("doc_id", ""),
                    partition_id=cd.get("partition_id", ""),
                    content=cd.get("content", ""),
                    metadata=cd.get("metadata", {}),
                )
                self.chunks[cid] = chunk
                if chunk.partition_id:
                    self.partition_chunks.setdefault(chunk.partition_id, []).append(cid)

        # 加载向量
        for pid in self.partitions:
            emb_path = os.path.join(directory, f"emb_{pid}.npy")
            if os.path.exists(emb_path):
                self.partition_embeddings[pid] = np.load(emb_path)

        logger.info(
            f"索引已加载: {len(self.partitions)} 个分区, "
            f"{len(self.chunks)} 个分块"
        )