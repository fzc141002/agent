"""
模板更新执行器

根据文本梯度反馈，执行 KEEP/FIX/ADD/DISCARD 决策:
- KEEP: 保持不变
- FIX: 根据反馈修订模板
- ADD: 保留现有模板 + 新增变体
- DISCARD: 丢弃模板

基于论文 Figure 17 的 Update Prompt。
"""
from __future__ import annotations

import json
import logging
import uuid

from total_qa.config import TemplateConfig
from total_qa.llm_client import LLMClient
from total_qa.models.template import TemplateDecision, ThoughtTemplate

logger = logging.getLogger(__name__)

# ── 模板更新 Prompt (论文 Figure 17) ─────────────────────────────────

SYSTEM_PROMPT_UPDATE = """Role. You will edit a reasoning template based on the FEEDBACK.

Output constraints:
• Return ONLY a valid JSON object matching the SCHEMA below.
• No markdown, no extra text. Use double quotes for all keys/strings.

SCHEMA:
{
  "template_id": "string",
  "template_name": "string",
  "description": "string",
  "target_source": "string",
  "reason_flow": ["string", "..."],
  "input_vars": ["string", "..."],
  "output_var": "string",
  "example": {
    "example_problem": "string",
    "solution_steps": ["string", "..."],
    "final_answer": "string"
  }
}

Current Template:
{template_json}

FEEDBACK:
{feedback}

Instruction. Revise the template to address the FEEDBACK while preserving reusable structure and staying within the SCHEMA. Respond only with the JSON object."""


class TemplateUpdater:
    """
    模板更新执行器

    执行流程:
    1. 遍历所有带决策的模板
    2. 对 FIX/ADD 决策，调用 LLM 更新模板
    3. 对 DISCARD 决策，移除模板
    4. 对 KEEP 决策，保持不变
    """

    def __init__(self, llm: LLMClient, config: TemplateConfig | None = None):
        self.llm = llm
        self.config = config or TemplateConfig()

    def update(
        self, templates: list[ThoughtTemplate]
    ) -> list[ThoughtTemplate]:
        """
        执行模板更新

        Args:
            templates: 带决策和反馈的模板列表

        Returns:
            更新后的模板列表 (可能增减)
        """
        updated: list[ThoughtTemplate] = []
        stats = {"KEEP": 0, "FIX": 0, "ADD": 0, "DISCARD": 0}

        for template in templates:
            decision = template.decision or TemplateDecision.KEEP
            stats[decision.value] += 1

            if decision == TemplateDecision.KEEP:
                # 保持不变
                updated.append(template)

            elif decision == TemplateDecision.DISCARD:
                # 丢弃
                logger.info(f"丢弃模板: {template.template_id} ({template.template_name})")

            elif decision == TemplateDecision.FIX:
                # 修订
                fixed = self._fix_template(template)
                if fixed:
                    updated.append(fixed)
                    logger.info(
                        f"修订模板: {template.template_id} → {fixed.template_id}"
                    )
                else:
                    # 修订失败，保留原模板
                    updated.append(template)

            elif decision == TemplateDecision.ADD:
                # 保留现有 + 新增变体
                updated.append(template)
                new_variant = self._add_variant(template)
                if new_variant:
                    updated.append(new_variant)
                    logger.info(
                        f"新增变体: {new_variant.template_id} "
                        f"(基于 {template.template_id})"
                    )

        logger.info(
            f"更新完成: KEEP={stats['KEEP']}, FIX={stats['FIX']}, "
            f"ADD={stats['ADD']}, DISCARD={stats['DISCARD']}, "
            f"总数: {len(updated)}"
        )
        return updated

    def _fix_template(self, template: ThoughtTemplate) -> ThoughtTemplate | None:
        """修订模板 — 调用 LLM 根据反馈生成修订版"""
        template_json = json.dumps(template.to_dict(), ensure_ascii=False, indent=2)

        user_prompt = SYSTEM_PROMPT_UPDATE.format(
            template_json=template_json,
            feedback=template.feedback,
        )

        try:
            result = self.llm.chat_json("", user_prompt, temperature=0.2)
        except Exception as e:
            logger.error(f"模板修订 LLM 调用失败: {e}")
            return None

        if not isinstance(result, dict):
            logger.warning(f"模板修订返回非 dict: {type(result)}")
            return None

        try:
            fixed = ThoughtTemplate(
                template_id=result.get("template_id", template.template_id),
                template_name=result.get("template_name", template.template_name),
                description=result.get("description", template.description),
                target_source=result.get("target_source", template.target_source),
                reason_flow=result.get("reason_flow", template.reason_flow),
                input_vars=result.get("input_vars", template.input_vars),
                output_var=result.get("output_var", template.output_var),
                example=result.get("example", template.example),
            )
            # 清除运行时状态
            fixed.score = 0.0
            fixed.hit_count = 0
            fixed.miss_count = 0
            fixed.decision = None
            fixed.feedback = ""
            return fixed
        except Exception as e:
            logger.error(f"解析修订模板失败: {e}")
            return None

    def _add_variant(self, template: ThoughtTemplate) -> ThoughtTemplate | None:
        """新增变体 — 基于反馈生成新模板，保留原模板"""
        template_json = json.dumps(template.to_dict(), ensure_ascii=False, indent=2)

        add_instruction = (
            f"{template.feedback}\n\n"
            "Create a NEW variant of this template that addresses the coordination issue. "
            "The original template should remain unchanged. Give the new variant a different template_id and name."
        )

        user_prompt = SYSTEM_PROMPT_UPDATE.format(
            template_json=template_json,
            feedback=add_instruction,
        )

        try:
            result = self.llm.chat_json("", user_prompt, temperature=0.3)
        except Exception as e:
            logger.error(f"新增变体 LLM 调用失败: {e}")
            return None

        if not isinstance(result, dict):
            return None

        try:
            variant = ThoughtTemplate(
                template_id=result.get("template_id", f"TID_{uuid.uuid4().hex[:6]}"),
                template_name=result.get("template_name", ""),
                description=result.get("description", ""),
                target_source=result.get("target_source", template.target_source),
                reason_flow=result.get("reason_flow", []),
                input_vars=result.get("input_vars", []),
                output_var=result.get("output_var", ""),
                example=result.get("example", {}),
            )
            return variant
        except Exception as e:
            logger.error(f"解析新增变体失败: {e}")
            return None