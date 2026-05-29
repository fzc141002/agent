"""
人工链路 → 模板构建

将领域专家提供的 "问题 → 步骤链 → 答案" 三元组，
通过 LLM 调用论文的 Template Construction Prompt，生成组合式子模板。
"""
from __future__ import annotations

import json
import logging
from typing import Any

from total_qa.config import TemplateConfig
from total_qa.llm_client import LLMClient
from total_qa.models.query_trace import HumanChain, QueryTrace
from total_qa.models.template import ThoughtTemplate

logger = logging.getLogger(__name__)

# ── 论文 Template Construction Prompt (Figure 15) ──────────────────────────

SYSTEM_PROMPT_CONSTRUCT = """你是一个推理策略专家。给定一个复杂的多步骤问题、其完整解决方案和最终答案，请提取出一个结构化的问题解决模板，该模板由可复用的子模板组成。

请以 JSON 格式返回结果，包含以下结构：
1. 策略名称 (template_name)：清晰的中文名称
2. 方法描述 (description)：简要描述该方法的中文说明
3. 推理流程 (reason_flow)：解决类似问题的逐步推理步骤，用中文描述
4. 示例应用 (example)，包括：
   - 问题陈述 (example_problem)：一个匹配该推理模式的问题
   - 解决步骤 (solution_steps)：逐步解决方案
   - 最终答案 (final_answer)：该问题的答案
5. sub_templates：一个字典列表，每个字典代表一个推理子模板，包含：
   - template_name：该子策略的描述性中文名称
   - description：该子策略的简要中文描述
   - reason_flow：该子任务涉及的推理步骤列表（中文）
   - example：该子模板的示例应用，包括：
     - example_problem：匹配该推理模式的问题
     - solution_steps：该问题的逐步解决方案
     - final_answer：该问题的答案

指令约束：仅以 JSON 格式响应，不要有任何解释说明。"""

USER_PROMPT_TEMPLATE = """问题：
\"\"\" {problem} \"\"\"

解决方案：
\"\"\" {solution} \"\"\"

最终答案：
\"\"\" {answer} \"\"\""""


class HumanChainBuilder:
    """
    人工链路 → 模板构建器

    流程:
    1. 接收 HumanChain 列表
    2. 将每条链路的步骤链格式化为 solution
    3. 调用 LLM 生成组合式子模板
    4. 解析 LLM 输出为 ThoughtTemplate 对象
    """

    def __init__(self, llm: LLMClient, config: TemplateConfig | None = None):
        self.llm = llm
        self.config = config or TemplateConfig()

    def build_from_chains(self, chains: list[HumanChain]) -> list[ThoughtTemplate]:
        """
        从多个人工链路构建模板池

        Args:
            chains: 人工提供的链路列表

        Returns:
            去重后的 ThoughtTemplate 列表
        """
        all_templates: list[ThoughtTemplate] = []

        for chain in chains:
            templates = self._build_from_single_chain(chain)
            all_templates.extend(templates)
            logger.info(
                f"链路 '{chain.query[:30]}...' → 生成 {len(templates)} 个子模板"
            )

        logger.info(f"共从 {len(chains)} 条链路生成 {len(all_templates)} 个子模板")
        return all_templates

    def _build_from_single_chain(self, chain: HumanChain) -> list[ThoughtTemplate]:
        """从单条人工链路构建模板"""
        # 格式化 solution
        solution = self._format_solution(chain)

        # 构造 prompt
        user_prompt = USER_PROMPT_TEMPLATE.format(
            problem=chain.query,
            solution=solution,
            answer=chain.answer,
        )

        # 调用 LLM
        try:
            result = self.llm.chat_json(
                SYSTEM_PROMPT_CONSTRUCT, user_prompt, temperature=0.2
            )
        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            return []

        # 解析结果
        templates = self._parse_llm_output(result, chain)
        return templates

    def _format_solution(self, chain: HumanChain) -> str:
        """将人工链路的步骤格式化为 solution 文本"""
        parts = []
        for i, step in enumerate(chain.steps, 1):
            sub_query = step.get("sub_query", "")
            target = step.get("target_source", "")
            action = step.get("action", "")
            parts.append(
                f"Step {i} [target: {target}]: {sub_query}"
                + (f" — {action}" if action else "")
            )
        return "\n".join(parts)

    def _parse_llm_output(
        self, result: dict | list, chain: HumanChain
    ) -> list[ThoughtTemplate]:
        """解析 LLM 输出为 ThoughtTemplate 列表"""
        templates = []

        if isinstance(result, list):
            items = result
        elif isinstance(result, dict):
            # 检查是否有 sub_templates
            if "sub_templates" in result:
                items = result["sub_templates"]
            else:
                items = [result]
        else:
            logger.warning(f"无法解析 LLM 输出类型: {type(result)}")
            return []

        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                template = ThoughtTemplate(
                    template_name=item.get("template_name", ""),
                    description=item.get("description", ""),
                    target_source=self._infer_target_source(item, chain),
                    reason_flow=item.get("reason_flow", []),
                    input_vars=self._infer_input_vars(item),
                    output_var=self._infer_output_var(item),
                    example=item.get("example", {}),
                )
                templates.append(template)
            except Exception as e:
                logger.warning(f"解析模板失败: {e}")
                continue

        # 限制每个链路最多生成的子模板数
        return templates[: self.config.max_sub_templates_per_chain]

    def _infer_target_source(self, item: dict, chain: HumanChain) -> str:
        """从模板内容和人工链路推断 target_source"""
        desc = item.get("description", "").lower()
        name = item.get("template_name", "").lower()
        reason_flow = " ".join(item.get("reason_flow", [])).lower()
        example = item.get("example", {})
        example_problem = str(example.get("example_problem", "")).lower()

        # 关键词映射：模板关键词 -> 可能的 target_source
        keyword_to_source = {
            # 司机相关
            "driver": "driver_schedule",
            "司机": "driver_schedule",
            "排班": "driver_schedule",
            "schedule": "driver_schedule",
            "entity status": "driver_schedule",
            "allocation": "driver_schedule",
            # 任务相关
            "task": "task_assignment",
            "任务": "task_assignment",
            "assignment": "task_assignment",
            # 车辆/资源相关
            "vehicle": "vehicle_resource",
            "资源": "vehicle_resource",
            "resource": "vehicle_resource",
        }

        # 1. 先从模板内容中匹配关键词
        combined_text = f"{name} {desc} {reason_flow} {example_problem}"
        for keyword, source in keyword_to_source.items():
            if keyword in combined_text:
                return source

        # 2. 从人工链路中的 target_source 匹配
        for step in chain.steps:
            target = step.get("target_source", "")
            if target:
                sub_query = step.get("sub_query", "").lower()
                # 检查子查询是否与模板描述相关
                # 提取子查询中的关键实体
                if any(kw in sub_query for kw in ["司机", "driver", "排班", "schedule"]):
                    if any(kw in combined_text for kw in ["driver", "entity", "status", "allocation", "schedule"]):
                        return target
                if any(kw in sub_query for kw in ["任务", "task", "分配", "assign"]):
                    if any(kw in combined_text for kw in ["task", "assignment", "constraint", "validation"]):
                        return target

        # 3. 直接返回人工链路中的第一个 target_source
        for step in chain.steps:
            target = step.get("target_source", "")
            if target:
                return target

        return ""

    @staticmethod
    def _infer_input_vars(item: dict) -> list[str]:
        """从 reason_flow 推断输入变量"""
        # 简单启发式：寻找 "来自上一步" / "上一步输出" 等关键词
        input_vars = []
        for step in item.get("reason_flow", []):
            if "上一步" in step or "来自" in step or "获取" in step:
                # 提取可能的变量名
                var_name = step.split("的")[-1].split("：")[-1].strip() if "的" in step else ""
                if var_name:
                    input_vars.append(var_name)
        return input_vars

    @staticmethod
    def _infer_output_var(item: dict) -> str:
        """从模板描述推断输出变量"""
        name = item.get("template_name", "")
        desc = item.get("description", "")
        # 取描述中的核心名词作为输出变量
        for keyword in ["查找", "获取", "确定", "提取", "识别"]:
            if keyword in desc:
                part = desc.split(keyword)[-1].strip()
                if part:
                    return part[:20]
        return name