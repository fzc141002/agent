"""
模板评分器

在验证集上评估每个模板的表现:
1. 用模板+文档对验证集问题进行预测
2. 比较预测与金标答案
3. 统计每个模板的命中/失误次数
4. 计算聚合分数 F(t_i)
"""
from __future__ import annotations

import json
import logging
from typing import Any

from total_qa.config import TemplateConfig
from total_qa.indexer.retriever import Retriever
from total_qa.llm_client import LLMClient
from total_qa.models.query_trace import QueryTrace
from total_qa.models.template import ThoughtTemplate

logger = logging.getLogger(__name__)

# ── 推理 Prompt ───────────────────────────────────────────────────────

SYSTEM_PROMPT_INFERENCE = """你是一个多步骤推理智能体。给定一个问题、一组思维模板和证据文档，按照相关模板逐步回答问题。

对于每一步，指出你正在使用哪个模板（通过 template_id）并展示你的推理过程。

最后，清晰地给出你的最终答案。

格式要求：
步骤 1 | TEMPLATE_ID: xxx | 推理: ...
步骤 2 | TEMPLATE_ID: xxx | 推理: ...
...
最终答案: [你的答案]"""


class TemplateScorer:
    """
    模板评分器

    核心逻辑:
    - F(t_i) = Σ f_i(q_train), 其中 f_i 仅统计模板 t_i 被选中时的查询表现
    - f_i = 1 如果预测正确, 0 如果错误
    - 也可以用 F1 / EM 等更细粒度的指标
    """

    def __init__(
        self,
        llm: LLMClient,
        retriever: Retriever,
        config: TemplateConfig | None = None,
    ):
        self.llm = llm
        self.retriever = retriever
        self.config = config or TemplateConfig()

    def score_templates(
        self,
        templates: list[ThoughtTemplate],
        eval_traces: list[QueryTrace],
    ) -> list[ThoughtTemplate]:
        """
        评估模板池中所有模板的分数

        Args:
            templates: 待评估的模板列表
            eval_traces: 评估用的查询轨迹 (含金标答案)

        Returns:
            更新了 score/hit_count/miss_count 的模板列表
        """
        # 重置统计
        for t in templates:
            t.hit_count = 0
            t.miss_count = 0
            t.score = 0.0

        # 对每条评估轨迹进行预测
        for trace in eval_traces:
            prediction, used_template_ids = self._predict_with_templates(
                trace.query, templates
            )

            # 判断预测是否正确
            is_correct = self._check_answer(prediction, trace.final_answer)

            # 更新被使用的模板的统计
            for tid in used_template_ids:
                for t in templates:
                    if t.template_id == tid:
                        if is_correct:
                            t.hit_count += 1
                        else:
                            t.miss_count += 1
                        break

        # 计算聚合分数
        for t in templates:
            total = t.hit_count + t.miss_count
            if total > 0:
                t.score = t.hit_count / total
            else:
                t.score = 0.0  # 未被使用

        # 日志
        for t in templates:
            if t.hit_count + t.miss_count > 0:
                logger.info(
                    f"模板 {t.template_id} ({t.template_name}): "
                    f"score={t.score:.3f}, hit={t.hit_count}, miss={t.miss_count}"
                )

        return templates

    def get_low_performing(
        self, templates: list[ThoughtTemplate]
    ) -> list[ThoughtTemplate]:
        """获取低于阈值的低效模板"""
        threshold = self.config.score_threshold
        return [t for t in templates if t.score < threshold and (t.hit_count + t.miss_count) > 0]

    def _predict_with_templates(
        self, query: str, templates: list[ThoughtTemplate]
    ) -> tuple[str, list[str]]:
        """
        用模板 + 文档对问题进行预测

        Returns:
            (预测答案, 使用的模板ID列表)
        """
        # 检索相关文档
        results = self.retriever.retrieve(query, top_k=5)
        evidence_parts = []
        for chunk, score in results:
            evidence_parts.append(f"[Doc: {chunk.doc_id}] {chunk.content[:300]}")
        evidence = "\n---\n".join(evidence_parts)

        # 构造模板描述
        template_desc_parts = []
        for t in templates:
            template_desc_parts.append(
                f"TEMPLATE_ID: {t.template_id}\n"
                f"  Name: {t.template_name}\n"
                f"  Description: {t.description}\n"
                f"  Target: {t.target_source}\n"
                f"  Steps: {json.dumps(t.reason_flow, ensure_ascii=False)}"
            )
        template_desc = "\n\n".join(template_desc_parts)

        # 调用 LLM
        user_prompt = (
            f"Question: {query}\n\n"
            f"Available Templates:\n{template_desc}\n\n"
            f"Evidence:\n{evidence}"
        )

        try:
            response = self.llm.chat(
                SYSTEM_PROMPT_INFERENCE, user_prompt, temperature=0.2
            )
        except Exception as e:
            logger.error(f"推理调用失败: {e}")
            return "", []

        # 解析使用的模板 ID
        used_ids = self._extract_template_ids(response)

        # 解析最终答案
        prediction = self._extract_final_answer(response)

        return prediction, used_ids

    @staticmethod
    def _extract_template_ids(response: str) -> list[str]:
        """从 LLM 响应中提取使用的模板 ID"""
        import re
        pattern = r"TEMPLATE_ID:\s*(TID_\w+)"
        matches = re.findall(pattern, response)
        return list(dict.fromkeys(matches))  # 去重保序

    @staticmethod
    def _extract_final_answer(response: str) -> str:
        """从 LLM 响应中提取最终答案"""
        import re
        # 匹配 "最终答案:" 或 "Final Answer:"
        match = re.search(r"(?:最终答案|Final Answer)[:：]\s*\[?(.*?)\]?\s*$", response, re.MULTILINE | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return response.strip()

    @staticmethod
    def _check_answer(prediction: str, gold: str) -> bool:
        """
        检查预测是否正确

        多级匹配: 精确匹配 -> 包含匹配 -> 关键词匹配 -> F1匹配
        """
        pred = prediction.strip().lower()
        g = gold.strip().lower()

        if not pred or not g:
            return False

        # 1. 精确匹配
        if pred == g:
            return True

        # 2. 包含匹配
        if g in pred or pred in g:
            return True

        # 3. 核心词匹配：提取金标答案中的关键信息词
        import re
        # 提取2字的核心词汇（更有意义的短词）
        gold_core_words = re.findall(r'[一-鿿]{2}', g)
        # 同时提取所有单字，用于检查核心动词/状态词
        gold_single_chars = re.findall(r'[一-鿿]', g)

        if gold_core_words:
            matched = 0
            for kw in gold_core_words:
                if kw in pred:
                    matched += 1
            # 如果至少有一个核心词匹配，认为正确
            if matched >= 1:
                return True

        # 检查核心单字（如"休"、"班"等关键状态字）
        # 过滤掉太常见的字
        common_chars = set('的是在有不为这那了着过就也还')
        gold_key_chars = [c for c in gold_single_chars if c not in common_chars]
        if gold_key_chars:
            char_matched = sum(1 for c in gold_key_chars if c in pred)
            # 如果超过50%的关键字匹配
            if char_matched >= len(gold_key_chars) * 0.5:
                return True

        # 4. F1 分数 (基于字符级)
        pred_chars = set(pred)
        gold_chars = set(g)
        if not pred_chars or not gold_chars:
            return False
        overlap = pred_chars & gold_chars
        precision = len(overlap) / len(pred_chars)
        recall = len(overlap) / len(gold_chars)
        if precision + recall == 0:
            return False
        f1 = 2 * precision * recall / (precision + recall)
        return f1 > 0.5