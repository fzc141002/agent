"""
文档 & 文本分区数据模型
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PartitionInfo:
    """
    文本分区信息

    每个分区对应一类文档（如"产品文档"、"区域数据"等），
    模板通过 target_source 字段指向具体分区。
    """
    partition_id: str = field(default_factory=lambda: f"PART_{uuid.uuid4().hex[:4]}")
    name: str = ""                  # 分区名称，如 "产品文档区"
    description: str = ""           # 分区描述
    metadata: dict[str, Any] = field(default_factory=dict)  # 额外元数据

    def to_dict(self) -> dict:
        return {
            "partition_id": self.partition_id,
            "name": self.name,
            "description": self.description,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> PartitionInfo:
        return cls(
            partition_id=d.get("partition_id", f"PART_{uuid.uuid4().hex[:4]}"),
            name=d.get("name", ""),
            description=d.get("description", ""),
            metadata=d.get("metadata", {}),
        )


@dataclass
class DocumentChunk:
    """文档分块"""
    chunk_id: str = field(default_factory=lambda: f"CHUNK_{uuid.uuid4().hex[:8]}")
    doc_id: str = ""                # 所属文档 ID
    partition_id: str = ""          # 所属分区 ID
    content: str = ""               # 文本内容
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None  # 向量表示 (延迟填充)

    def to_dict(self) -> dict:
        d = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "partition_id": self.partition_id,
            "content": self.content,
            "metadata": self.metadata,
        }
        if self.embedding is not None:
            d["embedding_dim"] = len(self.embedding)
        return d


@dataclass
class Document:
    """
    原始文档

    每个文档归属一个分区，加载时自动分块。
    """
    doc_id: str = field(default_factory=lambda: f"DOC_{uuid.uuid4().hex[:8]}")
    title: str = ""
    content: str = ""
    partition_id: str = ""          # 归属分区
    metadata: dict[str, Any] = field(default_factory=dict)
    chunks: list[DocumentChunk] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "content": self.content[:200] + "..." if len(self.content) > 200 else self.content,
            "partition_id": self.partition_id,
            "metadata": self.metadata,
            "num_chunks": len(self.chunks),
        }