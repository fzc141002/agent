"""
单步模板提取脚本

基于日志中的真实数据生成单步问题，提取并优化模板

用法:
    python -m total_qa.scripts.extract_single_step_templates --log total_qa/data/010L052.log
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

from total_qa.log_processor.indexer import LogIndexer
from total_qa.engine.log_query_engine import LogQueryEngine
from total_qa.llm_client import LLMClient
from total_qa.config import ProjectConfig
from total_qa.models.template import ThoughtTemplate

logger = logging.getLogger(__name__)


@dataclass
class SingleStepQuestion:
    """单步问题"""
    question: str
    category: str
    entities: dict[str, str]
    expected_answer_hint: str
    query_params: dict[str, Any]  # 用于验证查询


class SingleStepTemplateExtractor:
    """
    单步模板提取器

    流程:
      1. 从日志中提取真实实体
      2. 基于实体生成单步问题
      3. 执行查询验证答案
      4. 提取模板
      5. 合并相似模板
    """

    # 单步问题模板定义
    QUESTION_TEMPLATES = [
        {
            "category": "司机班次查询",
            "template": "{driver_name}今天排什么班？",
            "query_type": "driver_schedule",
            "target_source": "driver",
            "answer_field": "groupName",
        },
        {
            "category": "司机上班时间查询",
            "template": "{driver_name}今天几点上班？",
            "query_type": "driver_work_time",
            "target_source": "driver",
            "answer_field": "workTime1Json.startTime",
        },
        {
            "category": "司机下班时间查询",
            "template": "{driver_name}今天几点下班？",
            "query_type": "driver_work_time",
            "target_source": "driver",
            "answer_field": "workTime1Json.endTime",
        },
        {
            "category": "司机出勤状态查询",
            "template": "{driver_name}今天有没有上班？",
            "query_type": "driver_attendance",
            "target_source": "driver",
            "answer_field": "attendanceStatus",
        },
    ]

    def __init__(self, indexer: LogIndexer, llm: LLMClient | None = None):
        self.indexer = indexer
        self.llm = llm
        self._build_driver_index()

    def _build_driver_index(self):
        """构建司机索引"""
        self.drivers: dict[str, dict] = {}  # code -> fields
        self.name_to_code: dict[str, str] = {}

        # query 返回的是实体字典列表
        driver_results = self.indexer.query("driver")
        for entity in driver_results:
            code = entity.get("entity_id", "")
            if code and code not in self.drivers:
                fields = entity.get("fields", {})
                self.drivers[code] = fields
                name = fields.get("driverName", "")
                if name:
                    self.name_to_code[name] = code

        logger.info(f"加载 {len(self.drivers)} 个司机")

    def generate_questions(self, max_per_template: int = 5) -> list[SingleStepQuestion]:
        """生成单步问题"""
        questions = []

        for qt in self.QUESTION_TEMPLATES:
            count = 0
            for code, fields in self.drivers.items():
                if count >= max_per_template:
                    break

                name = fields.get("driverName", "")
                if not name:
                    continue

                # 检查是否有必要的字段
                answer_field = qt["answer_field"]
                if not self._has_field(fields, answer_field):
                    continue

                question = qt["template"].format(driver_name=name)

                questions.append(SingleStepQuestion(
                    question=question,
                    category=qt["category"],
                    entities={"driverCode": code, "driverName": name},
                    expected_answer_hint=self._get_field_value(fields, answer_field),
                    query_params={
                        "entity_type": qt["target_source"],
                        "field_name": "driverCode",
                        "field_value": code,
                    },
                ))
                count += 1

        logger.info(f"生成 {len(questions)} 个单步问题")
        return questions

    def _has_field(self, fields: dict, path: str) -> bool:
        """检查字段是否存在"""
        value = self._get_field_value(fields, path)
        return value is not None and value != ""

    def _get_field_value(self, fields: dict, path: str) -> Any:
        """获取嵌套字段值"""
        parts = path.split(".")
        value = fields
        for part in parts:
            if isinstance(value, dict):
                value = value.get(part)
            else:
                return None
        return value

    def validate_question(self, q: SingleStepQuestion) -> dict:
        """验证问题，执行查询获取真实答案"""
        # 执行查询
        result = self.indexer.query(
            q.query_params["entity_type"],
            q.query_params["field_name"],
            q.query_params["field_value"],
        )

        # 提取答案 - result 是实体字典列表
        answer = None
        for entity in result:
            fields = entity.get("fields", {})
            answer = self._get_field_value(fields,
                self._get_answer_field_for_category(q.category))
            if answer:
                break

        return {
            "question": q.question,
            "category": q.category,
            "entities": q.entities,
            "expected_hint": q.expected_answer_hint,
            "actual_answer": answer,
            "valid": answer is not None,
        }

    def _get_answer_field_for_category(self, category: str) -> str:
        """获取类别对应的答案字段"""
        mapping = {
            "司机班次查询": "groupName",
            "司机上班时间查询": "workTime1Json.startTime",
            "司机下班时间查询": "workTime1Json.endTime",
            "司机出勤状态查询": "attendanceStatus",
        }
        return mapping.get(category, "groupName")

    def extract_template(self, q: SingleStepQuestion, validation: dict) -> ThoughtTemplate:
        """从问题-答案对提取模板"""
        from total_qa.models.template import QueryStep

        # 确定答案字段
        answer_field = self._get_answer_field_for_category(q.category)

        # 构建抽象的 query_steps (不包含具体值)
        query_steps = [
            QueryStep(
                action="query",
                entity_type="driver",
                field_name="driverName",
                field_value="{driverName}",  # 变量占位符
                description="根据司机姓名查询司机信息",
            ),
            QueryStep(
                action="extract",
                entity_type="driver",
                field_name=answer_field,
                description=f"获取 {answer_field} 字段值",
            ),
        ]

        # 构建模板
        template = ThoughtTemplate(
            template_name=f"{q.category}",
            description=f"查询司机的{q.category.replace('查询', '')}，需要提供司机姓名",
            target_source="driver",
            query_steps=query_steps,
            input_vars=["driverName"],
            output_var=answer_field,
            examples=[q.question],
            source_question=q.question,
            source_answer=str(validation.get("actual_answer", "")),
        )

        return template

    def merge_templates(self, templates: list[ThoughtTemplate]) -> list[ThoughtTemplate]:
        """合并相同类别的模板"""
        merged: dict[str, ThoughtTemplate] = {}

        for t in templates:
            key = t.template_name
            if key not in merged:
                merged[key] = t
                t.examples = [t.source_question]
            else:
                existing = merged[key]
                if t.source_question and t.source_question not in existing.examples:
                    existing.examples.append(t.source_question)
                existing.hit_count += 1

        # 清理 examples 格式并计算 score
        for key, t in merged.items():
            # 保留前5个示例
            t.examples = t.examples[:5]
            # score = hit_count - miss_count
            t.score = t.hit_count - t.miss_count

        return list(merged.values())


def main():
    parser = argparse.ArgumentParser(description="提取单步查询模板")
    parser.add_argument(
        "--log", type=str,
        default=None,
        help="日志文件路径 (显式指定)"
    )
    parser.add_argument(
        "--carrier-team", type=str,
        default="010L052",
        help="车队编码 (与 --date 配合使用)"
    )
    parser.add_argument(
        "--date", type=str,
        default=None,
        help="日志日期 YYYY-MM-DD (与 --carrier-team 配合使用)"
    )
    parser.add_argument(
        "--output", type=str,
        default="total_qa/data/templates/single_step_templates.json",
        help="输出模板文件路径"
    )
    parser.add_argument(
        "--max-per-template", type=int, default=5,
        help="每个模板类型最多生成的问题数"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="详细日志"
    )
    args = parser.parse_args()

    # 确定日志文件路径
    if args.log:
        log_path = args.log
    elif args.carrier_team and args.date:
        log_path = f"total_qa/data/logs/{args.carrier_team}/{args.date}.log"
    else:
        # 默认查找最新的日志
        log_path = "total_qa/data/logs/010L052/2026-05-28.log"

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    # 加载索引
    indexer = LogIndexer()
    indexer.build_index(log_path)

    # 提取模板
    extractor = SingleStepTemplateExtractor(indexer)

    # 生成问题
    questions = extractor.generate_questions(args.max_per_template)

    # 验证并提取模板
    templates = []
    stats = {"valid": 0, "invalid": 0}

    for q in questions:
        validation = extractor.validate_question(q)
        if validation["valid"]:
            template = extractor.extract_template(q, validation)
            templates.append(template)
            stats["valid"] += 1
        else:
            stats["invalid"] += 1
            logger.debug(f"无效问题: {q.question}")

    logger.info(f"验证结果: {stats}")

    # 合并模板
    merged = extractor.merge_templates(templates)

    # 保存
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    output_data = [t.to_dict() for t in merged]
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n提取完成:")
    print(f"  生成问题: {len(questions)}")
    print(f"  有效问题: {stats['valid']}")
    print(f"  合并后模板: {len(merged)}")
    print(f"  输出文件: {args.output}")

    # 打印模板摘要
    print("\n模板列表:")
    for t in merged:
        print(f"  - {t.template_name}: hit={t.hit_count}, input={t.input_vars}")


if __name__ == "__main__":
    main()
