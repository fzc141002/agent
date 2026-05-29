"""
真实数据驱动的模板进化器

核心原则：
1. 所有实体来自真实日志数据
2. 每个模板必须经过真实的日志查询验证
3. 命中率反映真实的查询效果
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from total_qa.config import ProjectConfig
from total_qa.llm_client import LLMClient
from total_qa.models.template import ThoughtTemplate
from total_qa.question_generator import GeneratedQuestion
from total_qa.log_processor.parser import LogParser
from total_qa.log_processor.indexer import LogIndexer

logger = logging.getLogger(__name__)


@dataclass
class RealEvolutionResult:
    """真实数据驱动的进化结果"""
    run_id: str
    questions: list[GeneratedQuestion]
    steps_chains: list[dict] = field(default_factory=list)
    seed_templates: list[ThoughtTemplate] = field(default_factory=list)
    validated_templates: list[ThoughtTemplate] = field(default_factory=list)
    final_templates: list[ThoughtTemplate] = field(default_factory=list)
    statistics: dict = field(default_factory=dict)
    validation_details: list[dict] = field(default_factory=list)  # 验证详情


class RealDataEvolution:
    """
    真实数据驱动的模板进化器

    核心流程：
    1. 从日志提取真实实体
    2. 基于真实实体生成问题和步骤链
    3. 用真实数据构建模板示例
    4. 在真实日志上验证模板命中率
    5. 根据命中情况迭代优化
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        config: ProjectConfig | None = None,
    ):
        self.llm = llm or LLMClient()
        self.config = config or ProjectConfig()
        self.evolution_dir = os.path.join(
            os.path.dirname(__file__), "data", "real_evolution"
        )
        os.makedirs(self.evolution_dir, exist_ok=True)

        # 日志索引
        self.log_indexer: LogIndexer | None = None
        self.raw_log_content: str = ""

    def load_log(self, log_path: str) -> None:
        """加载并索引日志文件"""
        logger.info(f"加载日志文件: {log_path}")

        # 读取原始内容（用于后续查询）
        with open(log_path, "r", encoding="utf-8") as f:
            self.raw_log_content = f.read()

        # 构建索引
        self.log_indexer = LogIndexer()
        self.log_indexer.build_index(log_path)

        logger.info(f"日志加载完成，共 {len(self.raw_log_content)} 字符")

    def extract_real_entities(self) -> dict[str, list[str]]:
        """从日志中提取真实实体"""
        entities = {
            "drivers": [],
            "vehicles": [],
            "stations": [],
            "teams": [],
        }

        # 提取司机
        driver_pattern = re.compile(r"driverCode=([a-zA-Z0-9._]+)")
        entities["drivers"] = list(set(driver_pattern.findall(self.raw_log_content)))

        # 提取车辆
        vehicle_pattern = re.compile(r"vehicleNumber=([京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使领学警港澳][A-Z][A-Z0-9]{4,6})")
        entities["vehicles"] = list(set(vehicle_pattern.findall(self.raw_log_content)))

        # 提取站点
        station_pattern = re.compile(r"nodeName=([^,)]+(?:站|中心))")
        entities["stations"] = list(set(station_pattern.findall(self.raw_log_content)))

        # 提取车队
        team_pattern = re.compile(r"belongTeamName=([^,)]+车队)")
        entities["teams"] = list(set(team_pattern.findall(self.raw_log_content)))

        logger.info(f"提取实体: {len(entities['drivers'])} 司机, "
                   f"{len(entities['vehicles'])} 车辆, "
                   f"{len(entities['stations'])} 站点, "
                   f"{len(entities['teams'])} 车队")

        return entities

    def search_log(self, query: str, context_lines: int = 2) -> list[str]:
        """
        在日志中真实搜索

        Args:
            query: 搜索关键词或模式
            context_lines: 上下文行数

        Returns:
            匹配的日志片段列表
        """
        if not query or not isinstance(query, str):
            return []

        results = []
        lines = self.raw_log_content.split("\n")

        for i, line in enumerate(lines):
            if query.lower() in line.lower():
                # 获取上下文
                start = max(0, i - context_lines)
                end = min(len(lines), i + context_lines + 1)
                context = "\n".join(lines[start:end])
                results.append(context)

        return results

    def search_by_pattern(self, pattern: str) -> list[dict]:
        """
        按正则模式搜索日志

        Returns:
            匹配结果列表，每个结果包含匹配内容和位置
        """
        results = []
        regex = re.compile(pattern, re.IGNORECASE)

        for match in regex.finditer(self.raw_log_content):
            start = max(0, match.start() - 200)
            end = min(len(self.raw_log_content), match.end() + 200)
            context = self.raw_log_content[start:end]

            results.append({
                "match": match.group(),
                "position": match.start(),
                "context": context,
            })

        return results

    def evolve(
        self,
        questions: list[GeneratedQuestion],
        log_path: str,
        max_iterations: int = 2,
    ) -> RealEvolutionResult:
        """
        执行真实数据驱动的模板进化

        Args:
            questions: 问题列表
            log_path: 日志文件路径
            max_iterations: 最大迭代次数

        Returns:
            RealEvolutionResult
        """
        # 加载日志
        self.load_log(log_path)

        # 提取真实实体
        real_entities = self.extract_real_entities()

        # 创建运行目录
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(self.evolution_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        result = RealEvolutionResult(
            run_id=run_id,
            questions=questions,
        )

        logger.info(f"开始真实数据进化: {run_id}")

        # 1. 保存输入
        self._save_json(run_dir, "00_input.json", {
            "questions": [q.to_dict() for q in questions],
            "real_entities": real_entities,
            "log_path": log_path,
        })

        # 2. 基于真实数据推导步骤链
        logger.info("Step 1: 基于真实数据推导步骤链...")
        steps_chains = self._derive_steps_with_real_data(questions, real_entities)
        result.steps_chains = steps_chains
        self._save_json(run_dir, "01_steps_chains.json", {"chains": steps_chains})

        # 3. 基于真实数据生成模板
        logger.info("Step 2: 基于真实数据生成模板...")
        seed_templates = self._generate_templates_with_real_data(
            questions, steps_chains, real_entities
        )
        result.seed_templates = seed_templates
        self._save_templates(run_dir, "02_seed_templates.json", seed_templates)

        # 4. 在真实日志上验证模板
        logger.info("Step 3: 在真实日志上验证模板...")
        validated_templates, validation_details = self._validate_templates_on_log(
            seed_templates, questions
        )
        result.validated_templates = validated_templates
        result.validation_details = validation_details
        self._save_json(run_dir, "03_validation.json", validation_details)
        self._save_templates(run_dir, "03_validated_templates.json", validated_templates)

        # 5. 迭代优化低命中模板
        current_templates = validated_templates
        for iteration in range(1, max_iterations + 1):
            logger.info(f"Iteration {iteration}: 优化低命中模板...")

            iter_dir = os.path.join(run_dir, f"iter{iteration}")
            os.makedirs(iter_dir, exist_ok=True)

            # 找出低命中模板
            low_hit_templates = [t for t in current_templates if t.hit_count == 0]

            if not low_hit_templates:
                logger.info("所有模板都有命中，迭代结束")
                break

            # 优化模板
            optimized = self._optimize_low_hit_templates(
                low_hit_templates, real_entities, iteration
            )

            # 重新验证
            current_templates, new_details = self._validate_templates_on_log(
                optimized + [t for t in current_templates if t.hit_count > 0],
                questions
            )

            self._save_templates(iter_dir, "optimized.json", current_templates)
            self._save_json(iter_dir, "validation.json", new_details)

        result.final_templates = current_templates

        # 6. 统计
        result.statistics = {
            "total_questions": len(questions),
            "total_steps_chains": len([c for c in steps_chains if c.get("steps")]),
            "total_seed_templates": len(seed_templates),
            "total_validated": len(validated_templates),
            "templates_with_hits": len([t for t in current_templates if t.hit_count > 0]),
            "total_hits": sum(t.hit_count for t in current_templates),
            "avg_hit_rate": sum(t.hit_count for t in current_templates) / max(len(current_templates), 1),
        }
        self._save_json(run_dir, "04_statistics.json", result.statistics)

        logger.info(f"进化完成: {run_id}, 命中模板数: {result.statistics['templates_with_hits']}")
        return result

    def _derive_steps_with_real_data(
        self,
        questions: list[GeneratedQuestion],
        real_entities: dict[str, list[str]],
    ) -> list[dict]:
        """基于真实数据推导步骤链"""
        chains = []

        for q in questions:
            # 在日志中搜索相关问题涉及的真实数据
            search_results = []

            # 根据问题中的实体搜索
            for entity_type, entity_list in real_entities.items():
                for entity in entity_list[:5]:  # 限制搜索数量
                    if entity in q.question:
                        search_results.extend(self.search_log(entity)[:3])

            # 构建包含真实数据的 prompt
            real_data_context = "\n".join(search_results[:5]) if search_results else "未找到直接相关日志"

            prompt = f"""基于以下真实日志数据，推导问题的查询步骤链。

问题: {q.question}
类别: {q.category}

相关日志片段:
{real_data_context[:2000]}

请返回 JSON 格式：
{{
  "steps": [
    {{"sub_query": "具体查询内容（使用日志中的真实实体名）", "target_source": "数据源", "action": "动作"}}
  ]
}}"""

            try:
                result = self.llm.chat_json(
                    "你是调度系统专家，基于真实数据推导查询步骤。",
                    prompt,
                    temperature=0.2
                )
                chains.append({
                    "question": q.question,
                    "steps": result.get("steps", []),
                    "search_context_found": len(search_results) > 0,
                })
            except Exception as e:
                logger.error(f"推导步骤链失败: {e}")
                chains.append({"question": q.question, "steps": [], "error": str(e)})

        return chains

    def _generate_templates_with_real_data(
        self,
        questions: list[GeneratedQuestion],
        steps_chains: list[dict],
        real_entities: dict[str, list[str]],
    ) -> list[ThoughtTemplate]:
        """基于真实数据生成模板"""
        templates = []

        for i, q in enumerate(questions):
            chain = steps_chains[i] if i < len(steps_chains) else {}
            steps = chain.get("steps", [])

            if not steps:
                continue

            # 从真实实体中选择示例
            example_driver = real_entities["drivers"][0] if real_entities["drivers"] else "未知司机"
            example_station = real_entities["stations"][0] if real_entities["stations"] else "未知站点"
            example_vehicle = real_entities["vehicles"][0] if real_entities["vehicles"] else "未知车辆"

            prompt = f"""基于以下真实查询步骤生成推理模板。

问题: {q.question}
步骤链: {json.dumps(steps, ensure_ascii=False)}

真实实体示例（必须使用这些）:
- 司机: {', '.join(real_entities['drivers'][:5])}
- 站点: {', '.join(real_entities['stations'][:3])}
- 车辆: {', '.join(real_entities['vehicles'][:3])}

要求：
1. 模板示例必须使用上面列出的真实实体名称，不能编造
2. target_source 要与步骤链中的数据源对应

返回 JSON 格式：
{{
  "template_name": "模板名称",
  "description": "描述",
  "target_source": "数据源",
  "reason_flow": ["步骤1", "步骤2"],
  "example": {{
    "example_problem": "使用真实实体的问题示例",
    "solution_steps": "解决步骤",
    "final_answer": "答案"
  }}
}}"""

            try:
                result = self.llm.chat_json(
                    "你是模板生成专家，必须使用真实数据生成模板。",
                    prompt,
                    temperature=0.2
                )

                template = ThoughtTemplate(
                    template_name=result.get("template_name", ""),
                    description=result.get("description", ""),
                    target_source=result.get("target_source", ""),
                    reason_flow=result.get("reason_flow", []),
                    input_vars=[],
                    output_var="",
                    example=result.get("example", {}),
                    hit_count=0,  # 初始命中为0
                    miss_count=0,
                )
                templates.append(template)
            except Exception as e:
                logger.error(f"生成模板失败: {e}")

        return templates

    def _validate_templates_on_log(
        self,
        templates: list[ThoughtTemplate],
        questions: list[GeneratedQuestion],
    ) -> tuple[list[ThoughtTemplate], list[dict]]:
        """在真实日志上验证模板"""
        validated = []
        details = []

        for t in templates:
            detail = {
                "template_name": t.template_name,
                "target_source": t.target_source,
                "searches": [],
            }

            hit_count = 0

            # 从模板中提取关键词进行搜索
            # 1. 搜索 target_source
            if t.target_source:
                source_results = self.search_log(t.target_source)
                hit_count += len(source_results)
                detail["searches"].append({
                    "query": t.target_source,
                    "hits": len(source_results),
                })

            # 2. 搜索 reason_flow 中的关键词
            for step in t.reason_flow:
                # 提取步骤中的实体名
                entities_in_step = re.findall(r"[a-zA-Z][a-zA-Z0-9._]+", step)
                for entity in entities_in_step:
                    if len(entity) > 3:  # 过滤太短的
                        results = self.search_log(entity)
                        if results:
                            hit_count += 1
                            detail["searches"].append({
                                "query": entity,
                                "hits": len(results),
                            })

            # 3. 从示例中搜索
            example = t.example or {}
            example_problem = example.get("example_problem", "")
            if example_problem:
                # 搜索示例中的真实实体
                for driver in re.findall(r"[a-zA-Z][a-zA-Z0-9._]+", example_problem):
                    if driver in self.raw_log_content:
                        hit_count += 1
                        detail["searches"].append({
                            "query": driver,
                            "hits": "在日志中找到",
                        })

            # 更新模板命中数
            t.hit_count = hit_count
            validated.append(t)

            detail["total_hits"] = hit_count
            detail["has_hits"] = hit_count > 0
            details.append(detail)

        return validated, details

    def _optimize_low_hit_templates(
        self,
        templates: list[ThoughtTemplate],
        real_entities: dict[str, list[str]],
        iteration: int,
    ) -> list[ThoughtTemplate]:
        """优化低命中模板"""
        optimized = []

        for t in templates:
            prompt = f"""以下模板在真实日志上命中率为0，请优化。

模板名称: {t.template_name}
描述: {t.description}
target_source: {t.target_source}
推理步骤: {t.reason_flow}

真实日志中的实体（必须使用这些）:
- 司机: {', '.join(real_entities['drivers'][:5])}
- 站点: {', '.join(real_entities['stations'][:3])}

优化方向：
1. 调整 target_source 使其匹配日志中的真实数据源
2. 修改 reason_flow 使用更通用的查询模式
3. 示例必须使用真实实体

返回优化后的 JSON：
{{
  "template_name": "名称",
  "description": "描述",
  "target_source": "数据源",
  "reason_flow": ["步骤"],
  "example": {{"example_problem": "问题", "solution_steps": "步骤", "final_answer": "答案"}}
}}"""

            try:
                result = self.llm.chat_json(
                    "你是模板优化专家。",
                    prompt,
                    temperature=0.3
                )

                new_template = ThoughtTemplate(
                    template_name=result.get("template_name", t.template_name),
                    description=result.get("description", t.description),
                    target_source=result.get("target_source", t.target_source),
                    reason_flow=result.get("reason_flow", t.reason_flow),
                    input_vars=[],
                    output_var="",
                    example=result.get("example", {}),
                    hit_count=0,
                    miss_count=0,
                )
                optimized.append(new_template)
            except Exception as e:
                logger.error(f"优化模板失败: {e}")
                optimized.append(t)

        return optimized

    def _save_json(self, dir_path: str, filename: str, data: Any) -> None:
        filepath = os.path.join(dir_path, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_templates(
        self, dir_path: str, filename: str, templates: list[ThoughtTemplate]
    ) -> None:
        data = [t.to_dict() for t in templates]
        self._save_json(dir_path, filename, data)


def real_data_evolve(
    questions: list[GeneratedQuestion],
    log_path: str,
    max_iterations: int = 2,
) -> RealEvolutionResult:
    """便捷函数：真实数据驱动的模板进化"""
    manager = RealDataEvolution()
    return manager.evolve(questions=questions, log_path=log_path, max_iterations=max_iterations)
