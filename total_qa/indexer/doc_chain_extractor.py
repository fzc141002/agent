"""
文档链路提取器 — 从算法设计文档中自动提取查询路径

核心思路:
  算法设计文档 (.md) 本身包含隐含的查询链路
  (如: 算法概述 → 输入输出定义 → 核心逻辑 → 调用关系)
  本模块读取 .md 文档 → 调用 LLM 提取结构化查询路径 → 生成 HumanChain

支持目录分层:
  data/算法设计区/
  ├── DynamicScheduling/     ← 子分区 "算法设计区/DynamicScheduling"
  │   ├── 模块1.md
  │   └── 模块2.md
  └── StaticScheduling/      ← 子分区 "算法设计区/StaticScheduling"
      ├── 模块1.md
      └── 模块2.md

  每个子目录自动成为一个独立分区，分区名 = 父目录/子目录

用法:
  extractor = DocChainExtractor(llm)
  chains = extractor.extract_from_directory("total_qa/data/算法设计区/")
  documents, partitions = DocChainExtractor.scan_directory("total_qa/data/算法设计区/")
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from total_qa.llm_client import LLMClient
from total_qa.models.document import Document
from total_qa.models.query_trace import HumanChain, QueryTrace, TraceStep

logger = logging.getLogger(__name__)

# ── 链路提取 Prompt ──────────────────────────────────────────────────

SYSTEM_PROMPT_EXTRACT_CHAIN = """You are an expert at analyzing algorithm design documents and extracting structured query paths from them.

Given an algorithm design document (in markdown), identify:
1. What questions can be answered by this document
2. For each question, what is the step-by-step query path to find the answer within the document
3. Which section/part of the document each step refers to

Return a JSON array of query chains, each chain in this format:
{
  "query": "the question this document can answer",
  "steps": [
    {
      "sub_query": "what to look up at this step",
      "target_source": "section name or document partition this step refers to",
      "output_var": "variable name for the intermediate result",
      "input_vars": ["list of upstream variables this step depends on, if any"]
    }
  ],
  "answer": "the final answer this chain leads to"
}

Rules:
- Extract 2-5 query chains per document
- Each chain should have 2-4 steps
- Steps should reflect the actual logical flow in the document (e.g., overview → details → edge cases)
- target_source should be a meaningful section name from the document
- Prefer chains that require cross-referencing multiple sections (multi-hop)

Respond only in JSON array format."""


class DocChainExtractor:
    """
    文档链路提取器

    从算法设计 .md 文档中提取结构化查询路径:
    1. 读取文档内容
    2. 调用 LLM 分析文档结构，提取查询链路
    3. 转换为 HumanChain 对象

    支持子目录分层：每个子目录自动成为独立分区
    """

    def __init__(self, llm: LLMClient):
        self.llm = llm

    # ── 链路提取 ─────────────────────────────────────────────────────

    def extract_from_file(self, filepath: str) -> list[HumanChain]:
        """从单个 .md 文件提取查询链路"""
        filename = os.path.basename(filepath)
        logger.info(f"提取链路: {filename}")

        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        if not content.strip():
            logger.warning(f"文件为空: {filepath}")
            return []

        return self._extract_from_content(content, filename)

    def extract_from_directory(self, dirpath: str) -> list[HumanChain]:
        """
        递归提取目录下所有 .md 文件的查询链路

        自动遍历子目录（如 DynamicScheduling/, StaticScheduling/）
        """
        all_chains: list[HumanChain] = []

        if not os.path.isdir(dirpath):
            logger.warning(f"目录不存在: {dirpath}")
            return []

        # 先处理当前目录的 .md
        for filename in sorted(os.listdir(dirpath)):
            filepath = os.path.join(dirpath, filename)
            if os.path.isfile(filepath) and filename.endswith(".md"):
                chains = self.extract_from_file(filepath)
                all_chains.extend(chains)

        # 再递归处理子目录
        for filename in sorted(os.listdir(dirpath)):
            subdir = os.path.join(dirpath, filename)
            if os.path.isdir(subdir) and not filename.startswith("."):
                chains = self.extract_from_directory(subdir)
                all_chains.extend(chains)

        logger.info(f"从 {dirpath} 提取了 {len(all_chains)} 条查询链路")
        return all_chains

    def _extract_from_content(self, content: str, source_name: str) -> list[HumanChain]:
        """从文本内容提取查询链路"""
        # 截取前 4000 字符避免超出 token 限制
        truncated = content[:4000]

        user_prompt = (
            f"Document source: {source_name}\n\n"
            f"Document content:\n\"\"\"{truncated}\"\"\""
        )

        try:
            result = self.llm.chat_json(
                SYSTEM_PROMPT_EXTRACT_CHAIN, user_prompt, temperature=0.3
            )
        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            return []

        return self._parse_result(result, source_name)

    def _parse_result(self, result: Any, source_name: str) -> list[HumanChain]:
        """解析 LLM 输出为 HumanChain 列表"""
        chains: list[HumanChain] = []

        items = []
        if isinstance(result, list):
            items = result
        elif isinstance(result, dict):
            if "chains" in result:
                items = result["chains"]
            elif "query" in result:
                items = [result]

        for item in items:
            if not isinstance(item, dict):
                continue
            query = item.get("query", "")
            steps = item.get("steps", [])
            answer = item.get("answer", "")

            if not query or not steps:
                continue

            chain = HumanChain(
                query=query,
                steps=[
                    {
                        "sub_query": s.get("sub_query", ""),
                        "target_source": s.get("target_source", ""),
                        "output_var": s.get("output_var", f"var_{i+1}"),
                        "input_vars": s.get("input_vars", []),
                    }
                    for i, s in enumerate(steps)
                    if isinstance(s, dict)
                ],
                answer=answer,
            )
            chains.append(chain)

        logger.info(f"从 '{source_name}' 提取了 {len(chains)} 条查询链路")
        return chains

    # ── 文档扫描（支持子目录分层） ────────────────────────────────────

    @staticmethod
    def scan_directory(
        root_dir: str,
        root_partition: str = "算法设计区",
    ) -> tuple[list[Document], list[str]]:
        """
        递归扫描目录，将 .md 文件转为 Document，子目录自动成为子分区

        目录结构:
          root_dir/
          ├── DynamicScheduling/
          │   ├── 模块1.md    → partition="算法设计区/DynamicScheduling"
          │   └── 模块2.md    → partition="算法设计区/DynamicScheduling"
          ├── StaticScheduling/
          │   ├── 模块1.md    → partition="算法设计区/StaticScheduling"
          │   └── 模块2.md    → partition="算法设计区/StaticScheduling"
          └── overview.md     → partition="算法设计区"

        Returns:
            (documents, partition_names) 元组
        """
        documents: list[Document] = []
        partition_names: set[str] = set()

        if not os.path.isdir(root_dir):
            logger.warning(f"目录不存在: {root_dir}")
            return [], []

        # 根目录层的 .md 文件 → 归入根分区
        for filename in sorted(os.listdir(root_dir)):
            filepath = os.path.join(root_dir, filename)
            if os.path.isfile(filepath) and filename.endswith(".md"):
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                doc = Document(
                    title=filename.replace(".md", ""),
                    content=content,
                    partition_id=root_partition,
                    metadata={"source_file": filepath, "type": "algorithm_design"},
                )
                documents.append(doc)
                partition_names.add(root_partition)

        # 子目录 → 子分区
        for dirname in sorted(os.listdir(root_dir)):
            subdir = os.path.join(root_dir, dirname)
            if not os.path.isdir(subdir) or dirname.startswith("."):
                continue

            sub_partition = f"{root_partition}/{dirname}"
            partition_names.add(sub_partition)

            for filename in sorted(os.listdir(subdir)):
                filepath = os.path.join(subdir, filename)
                if not os.path.isfile(filepath) or not filename.endswith(".md"):
                    continue
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                doc = Document(
                    title=filename.replace(".md", ""),
                    content=content,
                    partition_id=sub_partition,
                    metadata={
                        "source_file": filepath,
                        "type": "algorithm_design",
                        "category": dirname,
                    },
                )
                documents.append(doc)

        partition_list = sorted(partition_names)
        logger.info(
            f"扫描 '{root_dir}': {len(documents)} 个文档, "
            f"{len(partition_list)} 个分区: {partition_list}"
        )
        return documents, partition_list