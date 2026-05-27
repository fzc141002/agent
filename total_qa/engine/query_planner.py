"""
查询规划器 — 给定问题 + 文档目录，梳理多步查询路径

核心流程:
  1. 扫描文档目录，构建"目录结构 + 各文档摘要"的索引
  2. 用户输入问题
  3. LLM 根据问题和文档索引，规划多步查询路径
  4. 输出结构化的 HumanChain（含 steps, target_source 等）
  5. 可选：将 HumanChain 转为 ThoughtTemplate

用法:
  from total_qa.engine.query_planner import QueryPlanner
  from total_qa.llm_client import LLMClient

  planner = QueryPlanner(LLMClient())
  chain = planner.plan("动态调度中资源召回的逻辑是什么？", "total_qa/data")
  print(chain)
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from total_qa.llm_client import LLMClient
from total_qa.models.query_trace import HumanChain
from total_qa.models.template import ThoughtTemplate

logger = logging.getLogger(__name__)

# ── 文档摘要 Prompt ──────────────────────────────────────────────────

SYSTEM_PROMPT_SUMMARIZE = """You are a document indexing expert. Given a document, produce a concise summary that captures:
1. What topics/sections this document covers
2. What kind of questions this document can answer
3. Key terms, entities, and concepts mentioned

Keep the summary under 150 words. Be specific about what information is available.
Respond in the same language as the document."""

# ── 查询规划 Prompt ──────────────────────────────────────────────────

SYSTEM_PROMPT_PLAN = """You are a query planning expert. Given a user's question, an index of available documents, and relevant document excerpts, plan a step-by-step query path to answer the question.

The document index shows:
- Partition names (the directory/category each document belongs to)
- Document titles and summaries
- Relevant document excerpts (key content from the most relevant documents)

Your task:
1. Analyze the question to identify what information is needed
2. Determine which documents (by partition) contain the relevant information
3. Plan 2-5 sequential query steps, where each step queries one partition
4. Later steps can depend on intermediate results from earlier steps

CRITICAL: Each step's sub_query MUST be concrete and specific, referencing actual concepts, fields, or logic from the documents — NOT vague descriptions like "check the logic" or "analyze the constraints".
For example:
  BAD:  "Examine resource recall and filtering logic to determine inclusion criteria"
  GOOD: "Check if the driver's schedule status (排班状态) is 'rest(休息)', which would cause the resource to be filtered out during the recall phase"
  BAD:  "Analyze feasibility constraints between tasks and resources"
  GOOD: "Look up the Auction matching constraints: whether the driver's vehicle type(车型) and shift time(班次时间) match the task requirements"

Use the document excerpts to ground your sub_queries in actual domain terminology and specific logic.

Output a JSON object with this structure:
{
  "query": "the original question",
  "steps": [
    {
      "sub_query": "specific, concrete query referencing actual document content",
      "target_source": "exact partition name from the index",
      "output_var": "variable name for the intermediate result",
      "input_vars": ["list of upstream variable names this step depends on, if any"]
    }
  ],
  "answer_strategy": "brief description of how the steps combine to answer the question"
}

Rules:
- target_source MUST match one of the partition names from the document index
- Each step should target a DIFFERENT partition (unless the question requires deep drilling)
- Use input_vars to chain steps: if step 2 needs step 1's result, list step 1's output_var
- sub_query MUST reference specific domain terms, data fields, or logic steps from the documents
- Avoid generic phrases like "analyze", "examine", "check the logic" — instead say WHAT to check
- Respond only in JSON format, no extra text"""

# ── 模板转化 Prompt ──────────────────────────────────────────────────

SYSTEM_PROMPT_TO_TEMPLATE = """You are an expert in reasoning strategies. Given a planned query path, extract a reusable reasoning template.

Return JSON:
{
  "template_name": "short descriptive name",
  "description": "what this template accomplishes",
  "target_source": "primary document partition",
  "reason_flow": ["step 1 description", "step 2 description", "..."],
  "input_vars": ["list of input variable names"],
  "output_var": "output variable name",
  "example": {
    "example_problem": "example question",
    "solution_steps": ["step 1", "step 2"],
    "final_answer": "example answer"
  }
}

Respond only in JSON format."""


class QueryPlanner:
    """
    查询规划器

    给定问题和文档目录，梳理多步查询路径：
    1. 扫描文档目录，构建索引（分区 + 摘要）
    2. LLM 规划查询步骤
    3. 输出 HumanChain
    """

    def __init__(self, llm: LLMClient):
        self.llm = llm
        self._doc_index: dict[str, list[dict]] = {}  # partition → [{title, summary}]

    # ── 核心方法 ─────────────────────────────────────────────────────

    def plan(
        self,
        question: str,
        doc_dir: str,
        max_steps: int = 5,
    ) -> HumanChain | None:
        """
        给定问题和文档目录，规划查询路径

        Args:
            question: 用户问题
            doc_dir: 文档目录路径
            max_steps: 最大查询步数

        Returns:
            规划好的 HumanChain，失败返回 None
        """
        # Step 1: 构建文档索引
        doc_index = self._build_doc_index(doc_dir)
        if not doc_index:
            logger.error(f"目录 {doc_dir} 中未找到文档")
            return None

        # Step 2: 格式化索引用于 LLM
        index_text = self._format_index(doc_index)
        logger.info(f"文档索引构建完成: {sum(len(v) for v in doc_index.values())} 个文档, "
                     f"{len(doc_index)} 个分区")

        # Step 3: 提取与问题相关的文档内容片段
        relevant_excerpts = self._extract_relevant_excerpts(question, doc_index)
        excerpts_text = ""
        if relevant_excerpts:
            excerpts_text = "\n\nRelevant Document Excerpts:\n" + "\n".join(relevant_excerpts)

        # Step 4: 调用 LLM 规划查询路径
        user_prompt = (
            f"Question: {question}\n\n"
            f"Document Index:\n{index_text}\n"
            f"{excerpts_text}\n"
            f"Plan a query path with at most {max_steps} steps. "
            f"Make each sub_query specific and grounded in the document content."
        )

        try:
            result = self.llm.chat_json(
                SYSTEM_PROMPT_PLAN, user_prompt, temperature=0.2
            )
        except Exception as e:
            logger.error(f"查询规划 LLM 调用失败: {e}")
            return None

        # Step 5: 解析结果
        chain = self._parse_plan_result(result, question)
        if chain:
            logger.info(f"查询规划完成: {len(chain.steps)} 个步骤")
        return chain

    def plan_to_template(
        self,
        question: str,
        doc_dir: str,
        answer: str | None = None,
    ) -> tuple[HumanChain | None, ThoughtTemplate | None]:
        """
        规划查询路径并转为可复用的 ThoughtTemplate

        Args:
            question: 用户问题
            doc_dir: 文档目录
            answer: 可选的标准答案（用于生成更高质量的模板）

        Returns:
            (HumanChain, ThoughtTemplate) 元组
        """
        chain = self.plan(question, doc_dir)
        if chain is None:
            return None, None

        # 如果有答案，更新 chain 的 answer
        if answer:
            chain.answer = answer

        template = self._chain_to_template(chain)
        return chain, template

    # ── 文档索引构建 ─────────────────────────────────────────────────

    def _build_doc_index(self, doc_dir: str) -> dict[str, list[dict]]:
        """
        扫描文档目录，构建分区 → 文档摘要的索引

        Returns:
            {partition_name: [{"title": ..., "summary": ...}, ...]}
        """
        if not os.path.isdir(doc_dir):
            logger.error(f"目录不存在: {doc_dir}")
            return {}

        doc_index: dict[str, list[dict]] = {}

        # 递归扫描
        self._scan_directory(doc_dir, doc_dir, doc_index)

        return doc_index

    def _scan_directory(
        self,
        root_dir: str,
        current_dir: str,
        doc_index: dict[str, list[dict]],
        relative_path: str = "",
    ) -> None:
        """递归扫描目录，构建文档索引"""
        # 确定分区名
        partition = relative_path if relative_path else os.path.basename(root_dir)

        # 处理当前目录的 .md 文件
        for filename in sorted(os.listdir(current_dir)):
            filepath = os.path.join(current_dir, filename)

            if os.path.isfile(filepath) and filename.endswith(".md"):
                title = filename.replace(".md", "")
                summary = self._summarize_doc(filepath, title)

                if partition not in doc_index:
                    doc_index[partition] = []
                doc_index[partition].append({
                    "title": title,
                    "summary": summary,
                    "filepath": filepath,
                })

        # 递归处理子目录
        for dirname in sorted(os.listdir(current_dir)):
            subdir = os.path.join(current_dir, dirname)
            if os.path.isdir(subdir) and not dirname.startswith("."):
                sub_relative = f"{relative_path}/{dirname}" if relative_path else dirname
                self._scan_directory(root_dir, subdir, doc_index, sub_relative)

    def _summarize_doc(self, filepath: str, title: str) -> str:
        """为单个文档生成摘要"""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            if not content.strip():
                return "(空文档)"

            # 截取前 3000 字符避免 token 限制
            truncated = content[:3000]

            summary = self.llm.chat(
                SYSTEM_PROMPT_SUMMARIZE,
                f"Document title: {title}\n\nContent:\n\"\"\"{truncated}\"\"\"",
                temperature=0.1,
            )
            return summary
        except Exception as e:
            logger.warning(f"文档摘要生成失败 ({title}): {e}")
            return f"(摘要生成失败)"

    # ── 文档内容提取 ─────────────────────────────────────────────────

    def _extract_relevant_excerpts(
        self, question: str, doc_index: dict[str, list[dict]]
    ) -> list[str]:
        """
        根据问题关键词，从文档中提取相关的内容片段

        策略: 简单关键词匹配 + LLM 辅助判断
        返回与问题最相关的文档段落
        """
        excerpts: list[str] = []
        # 收集所有文档路径
        all_docs: list[dict] = []
        for partition, docs in doc_index.items():
            for doc in docs:
                all_docs.append({**doc, "partition": partition})

        # 简单关键词匹配：从问题中提取关键词，在文档内容中搜索
        question_keywords = self._extract_keywords(question)

        for doc in all_docs:
            filepath = doc.get("filepath", "")
            if not filepath or not os.path.isfile(filepath):
                continue

            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
            except Exception:
                continue

            # 按段落分割，找到包含关键词的段落
            paragraphs = content.split("\n\n")
            matched_paras: list[str] = []

            for para in paragraphs:
                para_stripped = para.strip()
                if not para_stripped or len(para_stripped) < 20:
                    continue
                # 计算关键词命中率
                hit_count = sum(1 for kw in question_keywords if kw in para_stripped)
                if hit_count > 0:
                    matched_paras.append(para_stripped[:500])  # 限制段落长度

            if matched_paras:
                # 取命中最多的前3个段落
                excerpt_text = "\n---\n".join(matched_paras[:3])
                excerpts.append(
                    f"[{doc['partition']}/{doc['title']}]:\n{excerpt_text[:2000]}"
                )

        # 限制总长度
        return excerpts[:5]

    @staticmethod
    def _extract_keywords(text: str) -> list[str]:
        """
        从问题文本中提取关键词

        简单策略：分词后去除停用词，保留有意义的词
        """
        # 常见停用词
        stop_words = {
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都",
            "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你",
            "会", "着", "没有", "看", "好", "自己", "这", "他", "她", "它",
            "什么", "为什么", "怎么", "如何", "哪", "哪些", "多少", "几",
            "吗", "呢", "吧", "啊", "呀",
        }

        # 中文简单分词：按2-4字滑动窗口 + 单字
        keywords: list[str] = []
        # 先提取英文词
        import re
        eng_words = re.findall(r'[a-zA-Z][a-zA-Z0-9]*', text)
        keywords.extend(eng_words)

        # 提取中文片段（2-4字）
        chinese_chunks = re.findall(r'[\u4e00-\u9fff]{2,4}', text)
        for chunk in chinese_chunks:
            if chunk not in stop_words:
                keywords.append(chunk)

        # 也加入单字关键词（如果不在停用词中）
        for char in text:
            if '\u4e00' <= char <= '\u9fff' and char not in stop_words:
                keywords.append(char)

        return keywords

    # ── 格式化与解析 ─────────────────────────────────────────────────

    @staticmethod
    def _format_index(doc_index: dict[str, list[dict]]) -> str:
        """将文档索引格式化为文本，供 LLM 规划使用"""
        parts = []
        for partition, docs in sorted(doc_index.items()):
            parts.append(f"[Partition: {partition}]")
            for doc in docs:
                parts.append(f"  - {doc['title']}: {doc['summary'][:200]}")
            parts.append("")
        return "\n".join(parts)

    @staticmethod
    def _parse_plan_result(result: Any, question: str) -> HumanChain | None:
        """解析 LLM 规划结果为 HumanChain"""
        if isinstance(result, dict) and "steps" in result:
            steps = result["steps"]
            answer = result.get("answer_strategy", "")
        elif isinstance(result, dict) and "query" in result:
            steps = result.get("steps", [])
            answer = result.get("answer_strategy", "")
        else:
            logger.warning(f"无法解析规划结果: {type(result)}")
            return None

        if not steps:
            logger.warning("规划结果无步骤")
            return None

        chain = HumanChain(
            query=question,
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

        return chain

    # ── 模板转化 ─────────────────────────────────────────────────────

    def _chain_to_template(self, chain: HumanChain) -> ThoughtTemplate | None:
        """将查询链路转为可复用的 ThoughtTemplate"""
        # 构造 solution 文本
        solution_parts = []
        for i, step in enumerate(chain.steps, 1):
            sub_query = step.get("sub_query", "")
            target = step.get("target_source", "")
            solution_parts.append(
                f"Step {i} [target: {target}]: {sub_query}"
            )
        solution = "\n".join(solution_parts)

        user_prompt = (
            f"Problem:\n\"\"\" {chain.query} \"\"\"\n\n"
            f"Solution:\n\"\"\" {solution} \"\"\"\n\n"
            f"Final Answer:\n\"\"\" {chain.answer} \"\"\""
        )

        try:
            result = self.llm.chat_json(
                SYSTEM_PROMPT_TO_TEMPLATE, user_prompt, temperature=0.2
            )
        except Exception as e:
            logger.error(f"模板转化失败: {e}")
            return None

        if not isinstance(result, dict):
            return None

        return ThoughtTemplate(
            template_name=result.get("template_name", ""),
            description=result.get("description", ""),
            target_source=result.get("target_source", ""),
            reason_flow=result.get("reason_flow", []),
            input_vars=result.get("input_vars", []),
            output_var=result.get("output_var", ""),
            example=result.get("example", {}),
        )

    # ── 可视化 ───────────────────────────────────────────────────────

    @staticmethod
    def format_chain(chain: HumanChain) -> str:
        """将 HumanChain 格式化为可读文本"""
        lines = [f"问题: {chain.query}", ""]
        for i, step in enumerate(chain.steps, 1):
            sub_query = step.get("sub_query", "")
            target = step.get("target_source", "")
            output_var = step.get("output_var", "")
            input_vars = step.get("input_vars", [])

            lines.append(f"Step {i}: {sub_query}")
            lines.append(f"  → 目标分区: {target}")
            if input_vars:
                lines.append(f"  ← 依赖变量: {', '.join(input_vars)}")
            if output_var:
                lines.append(f"  → 产出变量: {output_var}")
            lines.append("")

        if chain.answer:
            lines.append(f"答题策略: {chain.answer}")

        return "\n".join(lines)