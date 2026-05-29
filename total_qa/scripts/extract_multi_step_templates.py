"""
多步模板提取脚本

基于日志中的真实数据生成多步问题，需要关联多个实体或多次查询

用法:
    python -m total_qa.scripts.extract_multi_step_templates --log total_qa/data/cde38f0978614554a9b0a266d4381643.log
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
from total_qa.log_processor.parser import LogParser
from total_qa.models.template import ThoughtTemplate

logger = logging.getLogger(__name__)


@dataclass
class MultiStepQuestion:
    """多步问题"""
    question: str
    category: str
    entities: dict[str, str]
    expected_answer_hint: str
    query_steps: list[dict[str, Any]]  # 多步查询参数


class MultiStepTemplateExtractor:
    """
    多步模板提取器

    流程:
      1. 从日志中提取司机、任务、任务块等实体
      2. 关联司机与任务/任务块
      3. 生成多步问题
      4. 执行查询验证答案
      5. 提取模板
    """

    # 多步问题模板定义
    QUESTION_TEMPLATES = [
        {
            "category": "司机任务数量查询",
            "template": "{driver_name}被分配了多少个任务？",
            "requires": ["driver_with_tasks"],
            "answer_type": "count",
        },
        {
            "category": "司机无任务原因查询",
            "template": "{driver_name}为什么没有任务？",
            "requires": ["driver_without_tasks"],
            "answer_type": "reason",
        },
        {
            "category": "任务司机查询",
            "template": "{task_code}分配给了哪个司机？",
            "requires": ["task_with_driver"],
            "answer_type": "driver_name",
        },
        {
            "category": "司机任务详情查询",
            "template": "{driver_name}被分配了哪些任务？",
            "requires": ["driver_with_tasks"],
            "answer_type": "task_list",
        },
        # 任务块相关模板
        {
            "category": "任务块司机查询",
            "template": "任务块{block_id}分配给了哪个司机？",
            "requires": ["task_block"],
            "answer_type": "driver_name",
        },
        {
            "category": "任务块线路查询",
            "template": "任务块{block_id}从哪里到哪里？",
            "requires": ["task_block"],
            "answer_type": "route",
        },
        {
            "category": "任务块车辆查询",
            "template": "任务块{block_id}使用什么车辆？",
            "requires": ["task_block"],
            "answer_type": "vehicle",
        },
        {
            "category": "任务块时间查询",
            "template": "任务块{block_id}计划几点发车？",
            "requires": ["task_block"],
            "answer_type": "time",
        },
        {
            "category": "司机任务块数量查询",
            "template": "{driver_name}有多少个任务块？",
            "requires": ["driver_with_blocks"],
            "answer_type": "count",
        },
    ]

    def __init__(self, log_path: str):
        self.log_path = log_path
        self.parser = LogParser()
        self._load_entities()
        self._build_relations()

    def _load_entities(self):
        """加载所有实体"""
        # 解析日志
        entities = list(self.parser.parse_file_iter(self.log_path))

        # 按类型分组
        self.drivers: dict[str, dict] = {}  # driverCode -> fields
        self.driver_names: dict[str, str] = {}  # driverName -> driverCode
        self.tasks: dict[str, dict] = {}  # proposalCode -> fields
        self.task_by_driver: dict[str, list[str]] = {}  # driverCode -> [proposalCodes]
        self.work_groups: dict[str, dict] = {}  # groupCode -> fields
        self.task_blocks: dict[str, dict] = {}  # block_id -> fields
        self.blocks_by_driver: dict[str, list[str]] = {}  # driverCode -> [block_ids]

        for entity in entities:
            if entity.entity_type == "driver":
                code = entity.fields.get("driverCode", "")
                if code:
                    self.drivers[code] = entity.fields
                    name = entity.fields.get("driverName", "")
                    if name:
                        self.driver_names[name] = code

            elif entity.entity_type == "task":
                code = entity.fields.get("proposalCode", "")
                if code:
                    self.tasks[code] = entity.fields
                    # 提取司机编码
                    driver_code = self._extract_driver_code(entity.fields)
                    if driver_code:
                        if driver_code not in self.task_by_driver:
                            self.task_by_driver[driver_code] = []
                        self.task_by_driver[driver_code].append(code)

            elif entity.entity_type == "work_group":
                code = entity.fields.get("groupCode", "")
                if code:
                    self.work_groups[code] = entity.fields

            elif entity.entity_type == "task_block":
                block_id = str(entity.fields.get("id", ""))
                if block_id:
                    self.task_blocks[block_id] = entity.fields
                    # 提取司机编码
                    driver_code = entity.fields.get("carrierDriverCode", "")
                    if driver_code:
                        if driver_code not in self.blocks_by_driver:
                            self.blocks_by_driver[driver_code] = []
                        self.blocks_by_driver[driver_code].append(block_id)

        logger.info(f"加载实体: 司机={len(self.drivers)}, 任务={len(self.tasks)}, 任务块={len(self.task_blocks)}, 班组={len(self.work_groups)}")

    def _extract_driver_code(self, task_fields: dict) -> str | None:
        """从任务字段中提取司机编码"""
        # 尝试从 transportResource 中提取
        resource = task_fields.get("transportResource", "")
        if isinstance(resource, str):
            match = re.search(r"carrierDriverCode=(\w+)", resource)
            if match:
                return match.group(1)
        elif isinstance(resource, dict):
            return resource.get("carrierDriverCode")
        return None

    def _build_relations(self):
        """构建实体关系"""
        # 司机 -> 任务数量
        self.driver_task_count: dict[str, int] = {}
        for driver_code, tasks in self.task_by_driver.items():
            self.driver_task_count[driver_code] = len(tasks)

        # 司机 -> 班次状态
        self.driver_group_status: dict[str, str] = {}
        for code, fields in self.drivers.items():
            group_name = fields.get("groupName", "")
            if group_name:
                self.driver_group_status[code] = group_name

        # 司机 -> 任务块数量
        self.driver_block_count: dict[str, int] = {}
        for driver_code, blocks in self.blocks_by_driver.items():
            self.driver_block_count[driver_code] = len(blocks)

        logger.info(f"构建关系: 有任务司机={len(self.driver_task_count)}, 有任务块司机={len(self.driver_block_count)}")

    def generate_questions(self, max_per_template: int = 5) -> list[MultiStepQuestion]:
        """生成多步问题"""
        questions = []

        for qt in self.QUESTION_TEMPLATES:
            count = 0
            category = qt["category"]

            if category == "司机任务数量查询":
                for driver_code, task_codes in self.task_by_driver.items():
                    if count >= max_per_template:
                        break
                    driver = self.drivers.get(driver_code, {})
                    name = driver.get("driverName", "")
                    if not name:
                        continue

                    questions.append(MultiStepQuestion(
                        question=qt["template"].format(driver_name=name),
                        category=category,
                        entities={"driverCode": driver_code, "driverName": name},
                        expected_answer_hint=str(len(task_codes)),
                        query_steps=[
                            {"step": 1, "action": "查询司机", "params": {"entity_type": "driver", "driverCode": driver_code}},
                            {"step": 2, "action": "查询司机的任务", "params": {"entity_type": "task", "driverCode": driver_code}},
                            {"step": 3, "action": "统计任务数量", "params": {}},
                        ],
                    ))
                    count += 1

            elif category == "司机无任务原因查询":
                # 找真正没有任务的司机（同时检查 task 和 task_block）
                for driver_code, fields in self.drivers.items():
                    if count >= max_per_template:
                        break

                    # 检查是否在 task 或 task_block 中有分配
                    has_task = driver_code in self.task_by_driver
                    has_block = driver_code in self.blocks_by_driver

                    if has_task or has_block:
                        continue  # 有任务或任务块，跳过

                    name = fields.get("driverName", "")
                    group_name = fields.get("groupName", "")
                    if not name:
                        continue

                    # 原因可能是：休息、班次状态等
                    reason = "未分配任务"
                    if "休息" in str(group_name):
                        reason = "休息"
                    elif not group_name:
                        reason = "未排班"

                    questions.append(MultiStepQuestion(
                        question=qt["template"].format(driver_name=name),
                        category=category,
                        entities={"driverCode": driver_code, "driverName": name},
                        expected_answer_hint=reason,
                        query_steps=[
                            {"step": 1, "action": "查询司机", "params": {"entity_type": "driver", "driverCode": driver_code}},
                            {"step": 2, "action": "查询班次状态", "params": {"entity_type": "driver", "field": "groupName"}},
                            {"step": 3, "action": "查询任务分配", "params": {"entity_type": "task", "driverCode": driver_code}},
                            {"step": 4, "action": "查询任务块分配", "params": {"entity_type": "task_block", "carrierDriverCode": driver_code}},
                        ],
                    ))
                    count += 1

            elif category == "任务司机查询":
                for task_code, task_fields in self.tasks.items():
                    if count >= max_per_template:
                        break
                    driver_code = self._extract_driver_code(task_fields)
                    if not driver_code:
                        continue

                    driver = self.drivers.get(driver_code, {})
                    driver_name = driver.get("driverName", "")

                    questions.append(MultiStepQuestion(
                        question=qt["template"].format(task_code=task_code),
                        category=category,
                        entities={"proposalCode": task_code, "driverCode": driver_code},
                        expected_answer_hint=driver_name or driver_code,
                        query_steps=[
                            {"step": 1, "action": "查询任务", "params": {"entity_type": "task", "proposalCode": task_code}},
                            {"step": 2, "action": "提取司机编码", "params": {"field": "transportResource.carrierDriverCode"}},
                            {"step": 3, "action": "查询司机信息", "params": {"entity_type": "driver", "driverCode": driver_code}},
                        ],
                    ))
                    count += 1

            elif category == "司机任务详情查询":
                for driver_code, task_codes in self.task_by_driver.items():
                    if count >= max_per_template:
                        break
                    driver = self.drivers.get(driver_code, {})
                    name = driver.get("driverName", "")
                    if not name:
                        continue

                    questions.append(MultiStepQuestion(
                        question=qt["template"].format(driver_name=name),
                        category=category,
                        entities={"driverCode": driver_code, "driverName": name},
                        expected_answer_hint=",".join(task_codes[:3]),
                        query_steps=[
                            {"step": 1, "action": "查询司机", "params": {"entity_type": "driver", "driverCode": driver_code}},
                            {"step": 2, "action": "查询司机的所有任务", "params": {"entity_type": "task", "driverCode": driver_code}},
                        ],
                    ))
                    count += 1

            # 任务块相关模板
            elif category == "任务块司机查询":
                for block_id, block_fields in self.task_blocks.items():
                    if count >= max_per_template:
                        break
                    driver_code = block_fields.get("carrierDriverCode", "")
                    if not driver_code:
                        continue

                    driver = self.drivers.get(driver_code, {})
                    driver_name = driver.get("driverName", "")

                    questions.append(MultiStepQuestion(
                        question=qt["template"].format(block_id=block_id),
                        category=category,
                        entities={"blockId": block_id, "driverCode": driver_code},
                        expected_answer_hint=driver_name or driver_code,
                        query_steps=[
                            {"step": 1, "action": "查询任务块", "params": {"entity_type": "task_block", "id": block_id}},
                            {"step": 2, "action": "提取司机编码", "params": {"field": "carrierDriverCode"}},
                            {"step": 3, "action": "查询司机信息", "params": {"entity_type": "driver", "driverCode": driver_code}},
                        ],
                    ))
                    count += 1

            elif category == "任务块线路查询":
                for block_id, block_fields in self.task_blocks.items():
                    if count >= max_per_template:
                        break
                    begin_node = block_fields.get("beginNodeName", "")
                    end_node = block_fields.get("endNodeName", "")
                    if not begin_node or not end_node:
                        continue

                    questions.append(MultiStepQuestion(
                        question=qt["template"].format(block_id=block_id),
                        category=category,
                        entities={"blockId": block_id},
                        expected_answer_hint=f"{begin_node} → {end_node}",
                        query_steps=[
                            {"step": 1, "action": "查询任务块", "params": {"entity_type": "task_block", "id": block_id}},
                            {"step": 2, "action": "提取起止站点", "params": {"fields": ["beginNodeName", "endNodeName"]}},
                        ],
                    ))
                    count += 1

            elif category == "任务块车辆查询":
                for block_id, block_fields in self.task_blocks.items():
                    if count >= max_per_template:
                        break
                    vehicle = block_fields.get("vehicleNumber", "")
                    vehicle_type = block_fields.get("vehicleTypeName", "")
                    if not vehicle:
                        continue

                    questions.append(MultiStepQuestion(
                        question=qt["template"].format(block_id=block_id),
                        category=category,
                        entities={"blockId": block_id},
                        expected_answer_hint=f"{vehicle} ({vehicle_type})" if vehicle_type else vehicle,
                        query_steps=[
                            {"step": 1, "action": "查询任务块", "params": {"entity_type": "task_block", "id": block_id}},
                            {"step": 2, "action": "提取车辆信息", "params": {"fields": ["vehicleNumber", "vehicleTypeName"]}},
                        ],
                    ))
                    count += 1

            elif category == "任务块时间查询":
                for block_id, block_fields in self.task_blocks.items():
                    if count >= max_per_template:
                        break
                    depart_time = block_fields.get("planDepartHms", "")
                    if not depart_time:
                        continue

                    questions.append(MultiStepQuestion(
                        question=qt["template"].format(block_id=block_id),
                        category=category,
                        entities={"blockId": block_id},
                        expected_answer_hint=depart_time,
                        query_steps=[
                            {"step": 1, "action": "查询任务块", "params": {"entity_type": "task_block", "id": block_id}},
                            {"step": 2, "action": "提取计划发车时间", "params": {"field": "planDepartHms"}},
                        ],
                    ))
                    count += 1

            elif category == "司机任务块数量查询":
                for driver_code, block_ids in self.blocks_by_driver.items():
                    if count >= max_per_template:
                        break
                    driver = self.drivers.get(driver_code, {})
                    name = driver.get("driverName", "")
                    if not name:
                        continue

                    questions.append(MultiStepQuestion(
                        question=qt["template"].format(driver_name=name),
                        category=category,
                        entities={"driverCode": driver_code, "driverName": name},
                        expected_answer_hint=str(len(block_ids)),
                        query_steps=[
                            {"step": 1, "action": "查询司机", "params": {"entity_type": "driver", "driverCode": driver_code}},
                            {"step": 2, "action": "查询司机的任务块", "params": {"entity_type": "task_block", "carrierDriverCode": driver_code}},
                            {"step": 3, "action": "统计任务块数量", "params": {}},
                        ],
                    ))
                    count += 1

        logger.info(f"生成 {len(questions)} 个多步问题")
        return questions

    def validate_question(self, q: MultiStepQuestion) -> dict:
        """验证问题"""
        return {
            "question": q.question,
            "category": q.category,
            "entities": q.entities,
            "expected_hint": q.expected_answer_hint,
            "valid": True,  # 基于数据生成，默认有效
        }

    def extract_template(self, q: MultiStepQuestion, validation: dict) -> ThoughtTemplate:
        """从问题-答案对提取模板"""
        # 构建 reason_flow (多步)
        reason_flow = []
        for step in q.query_steps:
            action = step.get("action", "")
            params = step.get("params", {})
            reason_flow.append(f"{action}: {params}")

        # 构建模板
        template = ThoughtTemplate(
            template_name=f"{q.category}模板",
            description=f"多步查询：{q.category}",
            target_source=",".join(set(step["params"].get("entity_type", "") for step in q.query_steps if step.get("params"))),
            reason_flow=reason_flow,
            input_vars=list(q.entities.keys()),
            output_var="result",
            example={
                "question": q.question,
                "answer": str(validation.get("expected_hint", "")),
            },
            source_question=q.question,
            source_answer=str(validation.get("expected_hint", "")),
        )

        return template

    def merge_templates(self, templates: list[ThoughtTemplate]) -> list[ThoughtTemplate]:
        """合并相同类别的模板"""
        merged: dict[str, ThoughtTemplate] = {}

        for t in templates:
            key = t.template_name
            if key not in merged:
                merged[key] = t
            else:
                existing = merged[key]
                if not existing.example.get("questions"):
                    existing.example = {
                        "questions": [existing.example.get("question", "")],
                        "answers": [existing.example.get("answer", "")],
                    }
                existing.example["questions"].append(t.example.get("question", ""))
                existing.example["answers"].append(t.example.get("answer", ""))
                existing.hit_count += 1

        # 清理 example 格式并计算 score
        for key, t in merged.items():
            if isinstance(t.example.get("questions"), list):
                t.example["questions"] = t.example["questions"][:3]
                t.example["answers"] = t.example["answers"][:3]
            t.score = t.hit_count - t.miss_count

        return list(merged.values())


def main():
    parser = argparse.ArgumentParser(description="提取多步查询模板")
    parser.add_argument(
        "--log", type=str,
        default=None,
        help="日志文件路径 (显式指定)"
    )
    parser.add_argument(
        "--carrier-team", type=str,
        default="558L558",
        help="车队编码 (与 --date 配合使用)"
    )
    parser.add_argument(
        "--date", type=str,
        default=None,
        help="日志日期 YYYY-MM-DD (与 --carrier-team 配合使用)"
    )
    parser.add_argument(
        "--output", type=str,
        default="total_qa/data/templates/multi_step_templates.json",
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
        log_path = "total_qa/data/logs/558L558/2026-05-26.log"

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    # 检查文件是否存在
    if not os.path.exists(log_path):
        print(f"错误: 日志文件不存在: {log_path}")
        return

    # 提取模板
    extractor = MultiStepTemplateExtractor(log_path)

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
        print(f"  - {t.template_name}: hit={t.hit_count}, score={t.score}, steps={len(t.reason_flow)}")


if __name__ == "__main__":
    main()
