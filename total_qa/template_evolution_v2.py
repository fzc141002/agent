"""
模板进化 - 基于文本梯度方法

当系统回答错误时，使用文本梯度方法自动进化模板。

流程：
1. 记录失败案例（问题 + 错误答案 + 正确答案）
2. 分析模板的推理错误
3. 生成文本梯度反馈
4. 根据反馈更新模板（FIX/ADD）
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from total_qa.config import ProjectConfig
from total_qa.llm_client import LLMClient
from total_qa.models.template import ThoughtTemplate, ToolCall
from total_qa.log_processor.indexer import LogIndexer
from total_qa.tools import ToolExecutor, ToolRegistry

logger = logging.getLogger(__name__)

EVOLUTION_DIR = os.path.join(os.path.dirname(__file__), "data", "template_evolution")


@dataclass
class FailedCase:
    """失败案例"""
    question: str
    wrong_answer: str
    correct_answer: str
    template_id: str
    carrier_team: str
    date: str
    query_steps: list[dict] = field(default_factory=list)
    tool_results: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvolutionResult:
    """进化结果"""
    run_id: str
    failed_case: FailedCase
    error_analysis: str = ""
    feedback: str = ""
    decision: str = "KEEP"  # KEEP, FIX, ADD, DISCARD
    updated_template: ThoughtTemplate | None = None
    new_template: ThoughtTemplate | None = None


class TextGradientEvolver:
    """
    文本梯度进化器

    使用文本梯度方法分析失败案例并进化模板
    """

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm
        if llm is None:
            try:
                config = ProjectConfig()
                self.llm = LLMClient(config.llm)
            except Exception as e:
                logger.warning(f"无法初始化 LLM: {e}")

        os.makedirs(EVOLUTION_DIR, exist_ok=True)

    def evolve_from_badcase(
        self,
        question: str,
        wrong_answer: str,
        correct_answer: str,
        template_id: str,
        carrier_team: str,
        date: str,
    ) -> EvolutionResult:
        """
        从 badcase 执行进化

        Args:
            question: 问题
            wrong_answer: 错误答案
            correct_answer: 正确答案
            template_id: 使用的模板ID
            carrier_team: 车队
            date: 日期

        Returns:
            EvolutionResult: 进化结果
        """
        # 创建运行目录
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(EVOLUTION_DIR, run_id)
        os.makedirs(run_dir, exist_ok=True)

        # 构建失败案例
        failed_case = FailedCase(
            question=question,
            wrong_answer=wrong_answer,
            correct_answer=correct_answer,
            template_id=template_id,
            carrier_team=carrier_team,
            date=date,
        )

        result = EvolutionResult(
            run_id=run_id,
            failed_case=failed_case,
        )

        # 保存输入
        self._save_json(run_dir, "00_input.json", {
            "question": question,
            "wrong_answer": wrong_answer,
            "correct_answer": correct_answer,
            "template_id": template_id,
            "carrier_team": carrier_team,
            "date": date,
        })

        # 1. 加载原始模板
        original_template = self._load_template(template_id)
        if not original_template:
            logger.error(f"未找到模板: {template_id}")
            result.decision = "KEEP"
            return result

        # 2. 重现查询过程
        query_steps, tool_results = self._replay_query(
            original_template, question, carrier_team, date
        )
        failed_case.query_steps = query_steps
        failed_case.tool_results = tool_results

        self._save_json(run_dir, "01_query_replay.json", {
            "query_steps": query_steps,
            "tool_results": {k: str(v)[:500] for k, v in tool_results.items()},
        })

        # 3. 分析错误原因
        error_analysis = self._analyze_error(failed_case, original_template)
        result.error_analysis = error_analysis

        self._save_json(run_dir, "02_error_analysis.json", {
            "error_analysis": error_analysis,
        })

        # 4. 生成文本梯度反馈
        feedback, decision = self._generate_feedback(
            failed_case, original_template, error_analysis
        )
        result.feedback = feedback
        result.decision = decision

        self._save_json(run_dir, "03_feedback.json", {
            "feedback": feedback,
            "decision": decision,
        })

        # 5. 根据决策执行更新
        if decision == "FIX":
            updated = self._fix_template(original_template, feedback, failed_case)
            result.updated_template = updated
            if updated:
                self._save_template(run_dir, "04_updated_template.json", updated)

        elif decision == "ADD":
            new_t = self._add_template(original_template, feedback, failed_case)
            result.new_template = new_t
            if new_t:
                self._save_template(run_dir, "04_new_template.json", new_t)

        # 保存最终结果
        self._save_json(run_dir, "05_result.json", {
            "run_id": run_id,
            "decision": decision,
            "feedback": feedback,
        })

        logger.info(f"进化完成: {run_id}, 决策: {decision}")
        return result

    def _load_template(self, template_id: str) -> ThoughtTemplate | None:
        """加载模板"""
        template_dir = os.path.join(os.path.dirname(__file__), "data", "templates")

        for filename in ["v2_tool_based_templates.json", "multi_step_templates.json", "single_step_templates.json"]:
            filepath = os.path.join(template_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for t in data:
                        if t.get("template_id") == template_id:
                            return ThoughtTemplate.from_dict(t)
        return None

    def _replay_query(
        self,
        template: ThoughtTemplate,
        question: str,
        carrier_team: str,
        date: str,
    ) -> tuple[list[dict], dict[str, Any]]:
        """重现查询过程"""
        log_path = f"total_qa/data/logs/{carrier_team}/{date}.log"
        if not os.path.exists(log_path):
            return [], {}

        indexer = LogIndexer()
        indexer.build_index(log_path)

        executor = ToolExecutor(indexer)

        # 提取变量（简化处理）
        variables = self._extract_variables(question, template)

        # 执行模板
        result = executor.execute_template(template, variables, question, date)

        return result.get("query_steps", []), result.get("tool_results", {})

    def _extract_variables(self, question: str, template: ThoughtTemplate) -> dict:
        """从问题中提取变量"""
        import re
        variables = {}

        for var in template.input_vars:
            if var == "driverCode":
                # 匹配英文编码
                match = re.search(r'\b([a-z]+\d*)\b', question, re.IGNORECASE)
                if match:
                    variables["driverCode"] = match.group(1).lower()
            elif var == "driverName":
                # 匹配中文名字
                match = re.search(r'[一-鿿]{2,4}', question)
                if match:
                    variables["driverName"] = match.group(0)

        return variables

    def _analyze_error(
        self,
        failed_case: FailedCase,
        template: ThoughtTemplate,
    ) -> str:
        """分析错误原因"""
        # 构建分析提示
        prompt = f"""分析以下问题回答错误的原因。

问题: {failed_case.question}

错误答案: {failed_case.wrong_answer[:500]}

正确答案: {failed_case.correct_answer}

使用的模板: {template.template_name}
模板工具调用:
{json.dumps([{"tool_id": tc.tool_id, "description": tc.description} for tc in template.tool_calls], ensure_ascii=False, indent=2)}

查询步骤结果:
{json.dumps(failed_case.query_steps, ensure_ascii=False, indent=2)}

请分析:
1. 模板哪里出了问题？
2. 缺少了什么关键步骤？
3. 应该如何修正？

只输出分析结果，不要其他内容。"""

        try:
            analysis = self.llm.chat(
                "你是一个模板分析专家，擅长分析推理模板的错误。",
                prompt,
                temperature=0.3
            )
            return analysis
        except Exception as e:
            logger.error(f"错误分析失败: {e}")
            return f"分析失败: {e}"

    def _generate_feedback(
        self,
        failed_case: FailedCase,
        template: ThoughtTemplate,
        error_analysis: str,
    ) -> tuple[str, str]:
        """
        生成文本梯度反馈

        Returns:
            (feedback, decision)
        """
        template_json = json.dumps(template.to_dict(), ensure_ascii=False, indent=2)

        prompt = f"""基于错误分析，生成模板反馈和决策。

模板:
{template_json}

错误分析:
{error_analysis}

正确答案: {failed_case.correct_answer}

请生成:
1. 具体的修改建议（文本梯度反馈）
2. 决策：FIX（修复现有模板）、ADD（新增变体模板）、KEEP（保持不变）

决策指南：
- FIX: 现有模板有问题，需要修复
- ADD: 现有模板正确但不完整，需要新增补充步骤的变体
- KEEP: 模板正确，问题是外部因素导致

返回 JSON 格式:
{{
  "feedback": "具体的修改建议",
  "decision": "FIX 或 ADD 或 KEEP"
}}"""

        try:
            response = self.llm.chat(
                "你是一个模板优化专家。",
                prompt,
                temperature=0.3
            )

            # 解析 JSON
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return result.get("feedback", ""), result.get("decision", "KEEP")

        except Exception as e:
            logger.error(f"反馈生成失败: {e}")

        return error_analysis, "KEEP"

    def _fix_template(
        self,
        template: ThoughtTemplate,
        feedback: str,
        failed_case: FailedCase,
    ) -> ThoughtTemplate | None:
        """修复模板"""
        template_json = json.dumps(template.to_dict(), ensure_ascii=False, indent=2)

        prompt = f"""根据反馈修复模板。

当前模板:
{template_json}

反馈:
{feedback}

正确答案示例: {failed_case.correct_answer}

请输出修复后的模板 JSON，保持原有结构，只修改必要的部分。
特别注意 tool_calls 数组，需要添加缺失的工具调用。

返回完整的模板 JSON。"""

        try:
            response = self.llm.chat(
                "你是一个模板工程师，擅长修复推理模板。",
                prompt,
                temperature=0.2
            )

            # 解析 JSON
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return ThoughtTemplate.from_dict(result)

        except Exception as e:
            logger.error(f"模板修复失败: {e}")

        return None

    def _add_template(
        self,
        template: ThoughtTemplate,
        feedback: str,
        failed_case: FailedCase,
    ) -> ThoughtTemplate | None:
        """新增变体模板"""
        template_json = json.dumps(template.to_dict(), ensure_ascii=False, indent=2)

        prompt = f"""基于现有模板创建新变体。

现有模板:
{template_json}

反馈说明需要补充的内容:
{feedback}

正确答案示例: {failed_case.correct_answer}

请创建一个新的模板变体，保持现有模板不变，新模板需要:
1. 有新的 template_id
2. 有新的 template_name（中文）
3. 添加缺失的工具调用步骤

返回新模板的 JSON。"""

        try:
            response = self.llm.chat(
                "你是一个模板工程师，擅长创建推理模板变体。",
                prompt,
                temperature=0.3
            )

            # 解析 JSON
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return ThoughtTemplate.from_dict(result)

        except Exception as e:
            logger.error(f"创建变体失败: {e}")

        return None

    def _save_json(self, dir_path: str, filename: str, data: Any) -> None:
        filepath = os.path.join(dir_path, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_template(self, dir_path: str, filename: str, template: ThoughtTemplate) -> None:
        self._save_json(dir_path, filename, template.to_dict())

    def apply_evolution(self, result: EvolutionResult) -> bool:
        """
        应用进化结果到模板文件

        Args:
            result: 进化结果

        Returns:
            是否成功应用
        """
        if result.decision == "KEEP":
            logger.info("决策为 KEEP，无需应用")
            return True

        template_dir = os.path.join(os.path.dirname(__file__), "data", "templates")
        v2_file = os.path.join(template_dir, "v2_tool_based_templates.json")

        # 加载现有模板
        with open(v2_file, "r", encoding="utf-8") as f:
            templates = json.load(f)

        if result.decision == "FIX" and result.updated_template:
            # 替换现有模板
            updated_dict = result.updated_template.to_dict()
            for i, t in enumerate(templates):
                if t.get("template_id") == updated_dict.get("template_id"):
                    templates[i] = updated_dict
                    break
            else:
                # 未找到，追加
                templates.append(updated_dict)

        elif result.decision == "ADD" and result.new_template:
            # 新增模板
            templates.append(result.new_template.to_dict())

        # 保存
        with open(v2_file, "w", encoding="utf-8") as f:
            json.dump(templates, f, ensure_ascii=False, indent=2)

        logger.info(f"已应用进化结果到 {v2_file}")
        return True


def evolve_template_from_badcase(
    question: str,
    wrong_answer: str,
    correct_answer: str,
    template_id: str,
    carrier_team: str,
    date: str,
    apply: bool = True,
) -> EvolutionResult:
    """
    从 badcase 进化模板的便捷函数

    Args:
        question: 问题
        wrong_answer: 错误答案
        correct_answer: 正确答案
        template_id: 模板ID
        carrier_team: 车队
        date: 日期
        apply: 是否应用到模板文件

    Returns:
        EvolutionResult
    """
    evolver = TextGradientEvolver()
    result = evolver.evolve_from_badcase(
        question=question,
        wrong_answer=wrong_answer,
        correct_answer=correct_answer,
        template_id=template_id,
        carrier_team=carrier_team,
        date=date,
    )

    if apply and result.decision in ("FIX", "ADD"):
        evolver.apply_evolution(result)

    return result
