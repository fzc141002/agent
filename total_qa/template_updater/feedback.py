"""
文本梯度反馈 (Text Gradient Feedback)

对低效模板，分析失败案例并生成自然语言反馈。
反馈区分两类错误:
  a) 检索错误 → 修改 target_source 或 reason_flow 中的查询策略
  b) 推理错误 → 修改 reason_flow 中的逻辑步骤

基于论文 Figure 16 的 Feedback Prompt。
"""
from __future__ import annotations

import json
import logging

from total_qa.config import TemplateConfig
from total_qa.indexer.retriever import Retriever
from total_qa.llm_client import LLMClient
from total_qa.models.query_trace import QueryTrace
from total_qa.models.template import TemplateDecision, ThoughtTemplate

logger = logging.getLogger(__name__)

# ── 文本梯度反馈 Prompt (论文 Figure 16) ─────────────────────────────

SYSTEM_PROMPT_FEEDBACK = """Role. You are improving a reasoning template where it was applied.

Current Template:
{template_json}

Failed Cases where this template was used:
{failed_cases}

Your task. Analyze the template's role in the prediction error:
• How the template led to the incorrect prediction
• What needs to be fixed in the template
• Specific feedback to get the correct answer

Also classify the error type:
• RETRIEVAL_ERROR: The template directed the search to the wrong document partition or used ineffective query terms
• REASONING_ERROR: The template's logic steps are flawed or incomplete
• BOTH: Both retrieval and reasoning issues

Decision Guide (choose exactly one at the end):
• FIX – Template needs revision to address the issues above
• DISCARD – Template is fundamentally incorrect
• KEEP – Template works perfectly AND failure is due to external factors (e.g., answer format)
• ADD – Template works perfectly BUT failure is due to system coordination issues (e.g., selection, multi-step integration)

Output format:
• Return bullets only for your analysis.
• On the SECOND-TO-LAST LINE, output error type: RETRIEVAL_ERROR or REASONING_ERROR or BOTH
• On the FINAL LINE, output exactly one of: **FIX** or **DISCARD** or **ADD** or **KEEP**"""


class TextGradientFeedback:
    """
    文本梯度反馈生成器

    对每个低效模板:
    1. 收集该模板参与的失败案例
    2. 调用 LLM 分析失败原因
    3. 生成文本梯度反馈 + 决策
    4. 区分检索错误 vs 推理错误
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

    def generate_feedback(
        self,
        low_performing: list[ThoughtTemplate],
        eval_traces: list[QueryTrace],
        predictions: dict[str, str] | None = None,
    ) -> list[ThoughtTemplate]:
        """
        为低效模板生成文本梯度反馈

        Args:
            low_performing: 低效模板列表
            eval_traces: 评估轨迹 (含金标答案)
            predictions: {query: prediction} 的预测结果缓存

        Returns:
            更新了 feedback 和 decision 的模板列表
        """
        for template in low_performing:
            # 收集失败案例
            failed_cases = self._collect_failed_cases(template, eval_traces)
            if not failed_cases:
                logger.info(f"模板 {template.template_id} 无失败案例，跳过")
                template.decision = TemplateDecision.KEEP
                continue

            # 生成反馈
            feedback, error_type, decision = self._generate_single_feedback(
                template, failed_cases
            )

            template.feedback = feedback
            template.decision = decision
            template.metadata = getattr(template, '_extra_metadata', {})
            # 存储错误类型到模板的 feedback 中
            template.feedback = f"[{error_type}] {feedback}"

            logger.info(
                f"模板 {template.template_id} ({template.template_name}): "
                f"decision={decision.value}, error_type={error_type}"
            )

        return low_performing

    def _collect_failed_cases(
        self, template: ThoughtTemplate, eval_traces: list[QueryTrace]
    ) -> list[dict]:
        """收集模板相关的失败案例"""
        failed_cases = []

        for trace in eval_traces:
            # 检查该轨迹中是否使用了此模板的 target_source
            for step in trace.steps:
                if step.target_source == template.target_source or \
                   template.template_name.lower() in step.sub_query.lower():
                    # 构造失败案例描述
                    failed_cases.append({
                        "query": trace.query,
                        "step_sub_query": step.sub_query,
                        "step_evidence": step.evidence[:200],
                        "gold_answer": trace.final_answer,
                    })
                    break  # 每条轨迹只取一个案例

        return failed_cases[:5]  # 限制案例数量

    def _generate_single_feedback(
        self, template: ThoughtTemplate, failed_cases: list[dict]
    ) -> tuple[str, str, TemplateDecision]:
        """
        为单个模板生成反馈

        Returns:
            (feedback_text, error_type, decision)
        """
        # 格式化模板 JSON
        template_json = json.dumps(template.to_dict(), ensure_ascii=False, indent=2)

        # 格式化失败案例
        cases_str = ""
        for i, case in enumerate(failed_cases):
            cases_str += (
                f"\nCase #{i}:\n"
                f"  Query: {case['query']}\n"
                f"  Sub-query: {case['step_sub_query']}\n"
                f"  Evidence: {case['step_evidence']}\n"
                f"  Gold Answer: {case['gold_answer']}\n"
            )

        # 调用 LLM
        user_prompt = SYSTEM_PROMPT_FEEDBACK.format(
            template_json=template_json,
            failed_cases=cases_str,
        )

        try:
            response = self.llm.chat("", user_prompt, temperature=0.3)
        except Exception as e:
            logger.error(f"反馈生成失败: {e}")
            return "生成反馈失败", "UNKNOWN", TemplateDecision.KEEP

        # 解析响应
        feedback, error_type, decision = self._parse_feedback_response(response)
        return feedback, error_type, decision

    @staticmethod
    def _parse_feedback_response(response: str) -> tuple[str, str, TemplateDecision]:
        """解析 LLM 反馈响应"""
        lines = response.strip().split("\n")

        # 提取决策 (最后一行)
        decision = TemplateDecision.KEEP
        last_line = lines[-1].strip() if lines else ""
        for dec in TemplateDecision:
            if f"**{dec.value}**" in last_line or dec.value in last_line:
                decision = dec
                break

        # 提取错误类型 (倒数第二行)
        error_type = "UNKNOWN"
        if len(lines) >= 2:
            second_last = lines[-2].strip()
            for et in ["RETRIEVAL_ERROR", "REASONING_ERROR", "BOTH"]:
                if et in second_last:
                    error_type = et
                    break

        # 反馈文本 (去掉最后两行)
        feedback_lines = lines[:-2] if len(lines) > 2 else lines
        feedback = "\n".join(feedback_lines).strip()

        return feedback, error_type, decision