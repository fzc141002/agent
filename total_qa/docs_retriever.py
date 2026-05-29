"""
算法文档检索模块

通过关键词 grep 检索相关文档段落，供 LLM 总结推理规则

用法:
    retriever = DocsRetriever()
    context = retriever.retrieve("为什么给司机分配了长距离任务？")
    print(context)
"""
from __future__ import annotations

import os
import re
import logging
from typing import Any

logger = logging.getLogger(__name__)

DOCS_DIR = os.path.join(os.path.dirname(__file__), "data/docs")


# 关键词到文档主题的映射
KEYWORD_MAPPING = {
    # 分配相关
    "分配": ["资源分配", "拍卖算法", "竞标", "匹配", "里程均衡"],
    "为什么": ["资源分配", "里程", "拍卖算法", "竞标策略", "里程均衡", "累计里程", "里程比率"],
    "任务分配": ["资源分配", "任务规划", "需求分组", "里程均衡"],

    # 里程相关
    "里程": ["里程", "累计里程", "里程均衡", "里程比率", "调整后里程比率"],
    "累积里程": ["累计里程", "里程均衡", "竞标", "里程比率", "调整后里程比率"],
    "长距离": ["里程", "行驶距离", "竞标", "里程均衡"],
    "里程均衡": ["里程均衡", "累计里程", "里程比率", "调整后里程比率"],

    # 司机相关
    "司机": ["资源", "司机", "竞标", "里程均衡"],
    "资源": ["资源分配", "资源召回", "拍卖", "里程均衡"],

    # 任务相关
    "任务": ["任务规划", "需求分组", "ALNS", "里程均衡"],
    "任务块": ["任务块", "任务规划", "里程均衡"],
    "需求": ["需求分组", "需求"],

    # 时间相关
    "时间": ["发车", "时间窗口", "调度"],
    "发车": ["发车", "计划时间"],

    # 线路相关
    "线路": ["线路", "路线", "OD"],
    "站点": ["站点", "节点", "node"],

    # 车辆相关
    "车辆": ["车辆", "vehicle", "资源"],
}

# 核心文档优先级（文件名 -> 权重）
DOC_PRIORITY = {
    "算法逻辑-模块5.1-Auction拍卖算法.md": 3.0,  # 最核心
    "多批次静态方案调度-模块二-重分配策略体系.md": 2.0,
    "算法逻辑-模块5-资源分配与匹配.md": 2.0,
    "算法逻辑-汇总文档.md": 1.5,
    "多批次静态方案调度-算法逻辑汇总.md": 1.5,
}

# 核心知识点（直接匹配，确保关键内容被检索到）
CORE_KNOWLEDGE = {
    "里程均衡": """
【里程均衡机制】
调整后里程比率 = (累计里程 - 平均里程) / 里程极差
- 比率 > 0：该资源里程高于平均，在竞标中被减去正值（降低竞争力）
- 比率 < 0：该资源里程低于平均，在竞标中被减去负值（提高竞争力）
- 比率 = 0：里程极差接近零时，比率设为0

这意味着：累积里程低的司机，竞标值会被提高，更容易获得任务分配。
""",
    "累计里程": """
【累计里程计算】
累计里程 = 原始里程 + Σ(已分配任务行驶距离)

里程均衡策略：低里程司机优先分配长距离任务，以实现里程均衡。
""",
}


class DocsRetriever:
    """算法文档检索器"""

    def __init__(self, docs_dir: str = DOCS_DIR):
        self.docs_dir = docs_dir
        self._docs_cache: dict[str, str] = {}
        self._load_docs()

    def _load_docs(self):
        """加载所有文档"""
        if not os.path.exists(self.docs_dir):
            logger.warning(f"文档目录不存在: {self.docs_dir}")
            return

        for root, _, files in os.walk(self.docs_dir):
            for filename in files:
                if filename.endswith(".md"):
                    filepath = os.path.join(root, filename)
                    with open(filepath, "r", encoding="utf-8") as f:
                        self._docs_cache[filepath] = f.read()

        logger.info(f"加载 {len(self._docs_cache)} 个文档文件")

    def _extract_keywords(self, question: str) -> list[str]:
        """从问题中提取关键词"""
        keywords = []
        for key in KEYWORD_MAPPING:
            if key in question:
                keywords.append(key)
        return keywords

    def _get_search_terms(self, keywords: list[str]) -> list[str]:
        """根据关键词获取搜索词"""
        search_terms = set()
        for kw in keywords:
            if kw in KEYWORD_MAPPING:
                search_terms.update(KEYWORD_MAPPING[kw])
        return list(search_terms)

    def _search_in_docs(self, search_terms: list[str], context_lines: int = 3) -> list[dict]:
        """在文档中搜索相关段落"""
        results = []

        for filepath, content in self._docs_cache.items():
            lines = content.split("\n")
            filename = os.path.basename(filepath)

            for i, line in enumerate(lines):
                for term in search_terms:
                    if term.lower() in line.lower():
                        # 提取上下文
                        start = max(0, i - context_lines)
                        end = min(len(lines), i + context_lines + 1)
                        context = "\n".join(lines[start:end])

                        results.append({
                            "filename": filename,
                            "term": term,
                            "line_number": i + 1,
                            "context": context,
                        })
                        break  # 一行只匹配一次

        return results

    def _deduplicate_results(self, results: list[dict]) -> list[dict]:
        """去重，合并相近结果"""
        seen = set()
        unique_results = []

        for r in results:
            key = (r["filename"], r["line_number"] // 10)  # 按10行分组去重
            if key not in seen:
                seen.add(key)
                unique_results.append(r)

        return unique_results

    def retrieve(self, question: str, max_results: int = 5) -> str:
        """
        根据问题检索相关文档内容

        Args:
            question: 用户问题
            max_results: 最多返回的结果数

        Returns:
            拼接后的文档上下文
        """
        context_parts = []

        # 0. 先检查核心知识点（扩展匹配）
        question_lower = question.lower()
        core_keywords = {
            "里程均衡": ["里程", "长距离", "短距离", "均衡", "分配原因", "为什么分配"],
            "累计里程": ["累积里程", "累计里程", "里程计算", "里程怎么算"],
        }
        for key, triggers in core_keywords.items():
            if key in question or any(t in question for t in triggers):
                if key in CORE_KNOWLEDGE:
                    context_parts.append(CORE_KNOWLEDGE[key].strip())

        # 1. 提取关键词
        keywords = self._extract_keywords(question)
        if not keywords and not context_parts:
            return ""

        if keywords:
            logger.info(f"提取关键词: {keywords}")

            # 2. 获取搜索词
            search_terms = self._get_search_terms(keywords)
            if search_terms:
                logger.info(f"搜索词: {search_terms}")

                # 3. 在文档中搜索
                results = self._search_in_docs(search_terms, context_lines=5)
                results = self._deduplicate_results(results)

                # 4. 按相关性排序（文档优先级 + 上下文长度）
                def get_priority(r):
                    filename = r["filename"]
                    return DOC_PRIORITY.get(filename, 1.0)

                results = sorted(results, key=lambda x: (get_priority(x), len(x["context"])), reverse=True)
                results = results[:max_results]

                # 5. 拼接上下文
                if results:
                    context_parts.append("\n【相关算法文档】")
                    for r in results:
                        context_parts.append(f"\n--- {r['filename']} (关键词: {r['term']}) ---")
                        context_parts.append(r["context"])

        return "\n".join(context_parts) if context_parts else ""

    def get_doc_summary(self) -> str:
        """获取文档目录概要"""
        summaries = []
        for filepath in self._docs_cache:
            filename = os.path.basename(filepath)
            summaries.append(f"- {filename}")
        return "算法文档目录:\n" + "\n".join(summaries)


def main():
    """测试入口"""
    logging.basicConfig(level=logging.INFO)

    retriever = DocsRetriever()

    # 测试问题
    questions = [
        "为什么给司机分配了长距离任务？",
        "司机的累积里程是怎么计算的？",
        "任务是如何分配的？",
    ]

    for q in questions:
        print(f"\n问题: {q}")
        print("-" * 50)
        context = retriever.retrieve(q)
        print(context[:500] if context else "未找到相关文档")


if __name__ == "__main__":
    main()
