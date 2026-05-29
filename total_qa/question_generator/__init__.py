"""
问题生成器 — 从日志自动生成调度相关问题

基于日志中的实体关系和业务逻辑，自动生成可能需要回答的问题。
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class GeneratedQuestion:
    """生成的问题"""
    question: str
    category: str  # 问题类别
    entities: dict[str, str]  # 涉及的实体
    answer_hint: str = ""  # 答案提示（如果有）
    priority: int = 1  # 优先级 1-5

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "category": self.category,
            "entities": self.entities,
            "answer_hint": self.answer_hint,
            "priority": self.priority,
        }


class QuestionGenerator:
    """
    问题生成器

    从日志中提取实体和关系，生成各种类型的调度问题
    """

    def __init__(self):
        # 实体提取模式
        self.patterns = {
            "driver": re.compile(r"driverCode=([a-zA-Z0-9._]+)"),
            "driver_name": re.compile(r"driverName=([^,)]+)"),
            "vehicle": re.compile(r"vehicleNumber=([京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使领学警港澳][A-Z][A-Z0-9]{4,6})"),
            "station": re.compile(r"nodeName=([^,)]+(?:站|中心))"),
            "node_code": re.compile(r"nodeCode=([0-9A-Z]+)"),
            "team": re.compile(r"belongTeamName=([^,)]+车队)"),
            "task_id": re.compile(r"proposalCode=([A-Z]{2}[0-9]+)"),
            "trans_need": re.compile(r"transNeedCode=([A-Z]{2}[0-9]+)"),
        }

        # 问题模板（按类别）
        self.question_templates = {
            "任务分配": [
                "为什么没有给 {driver} 安排任务？",
                "为什么给 {driver} 分配了 {station_count} 个站点的任务？",
                "为什么给 {driver} 分发了 {station1} 的{direction1}任务以及 {station2} 的{direction2}任务？",
                "{driver} 的任务分配是否符合工作量均衡原则？",
                "为什么 {driver} 的任务路线与其他司机不同？",
                "为什么 {driver} 没有被分配到 {station} 的任务？",
                "为什么 {driver1} 的任务量比 {driver2} 多？",
            ],
            "路线规划": [
                "为什么 {driver} 的路线从 {station1} 到 {station2}？",
                "{driver} 的路线规划是否最优？",
                "为什么 {driver} 需要从 {station1} 返回 {station2}？",
                "{driver} 的往返路线安排是否合理？",
                "为什么 {driver} 的路线绕行了 {station}？",
            ],
            "时间安排": [
                "{driver} 的任务时间安排是否在上班时间范围内？",
                "为什么 {driver} 的第一个任务从 {time} 开始？",
                "{driver} 是否有足够的休息时间？",
                "为什么 {driver} 的任务结束时间超过了下班时间？",
                "{driver} 的任务间隔时间是否合理？",
            ],
            "车辆匹配": [
                "为什么 {driver} 被分配到 {vehicle}？",
                "{vehicle} 是否满足 {station} 路线的车型要求？",
                "为什么 {driver} 没有被分配车辆？",
                "{driver} 的偏好车型是什么？为什么没有被满足？",
            ],
            "资源约束": [
                "为什么 {station} 的任务没有足够的司机？",
                "为什么 {team} 的任务分配不均衡？",
                "当天任务量是否超过了 {team} 的承载能力？",
                "为什么 {station} 的任务被分配给了其他车队？",
            ],
            "异常情况": [
                "为什么 {driver} 的方案缺少线路编码？",
                "为什么 {driver} 的任务被跳过？",
                "为什么 {driver} 的任务组合失败？",
                "为什么 {driver} 的任务时间范围不符合要求？",
            ],
            "对比分析": [
                "{driver1} 和 {driver2} 的任务分配有何差异？",
                "为什么 {driver1} 有任务而 {driver2} 没有？",
                "对比 {driver1} 和 {driver2} 的工作量是否合理？",
            ],
        }

    def generate_from_log(self, log_path: str) -> list[GeneratedQuestion]:
        """
        从日志文件生成问题

        Args:
            log_path: 日志文件路径

        Returns:
            生成的问题列表
        """
        # 提取实体
        entities = self._extract_entities(log_path)
        logger.info(f"从日志中提取到实体: {len(entities.get('drivers', []))} 个司机, "
                   f"{len(entities.get('stations', []))} 个站点")

        # 分析任务分配
        task_assignments = self._analyze_task_assignments(log_path, entities)

        # 生成问题
        questions = self._generate_questions(entities, task_assignments)

        # 去重和排序
        questions = self._deduplicate(questions)

        return questions

    def _extract_entities(self, log_path: str) -> dict[str, Any]:
        """从日志中提取实体"""
        entities = {
            "drivers": {},
            "vehicles": set(),
            "stations": {},
            "teams": set(),
            "tasks": set(),
            "raw_logs": [],
        }

        # 分批读取大文件
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                entities["raw_logs"].append(line)
                if len(entities["raw_logs"]) > 100000:  # 限制内存
                    break

        log_content = "\n".join(entities["raw_logs"][:50000])

        # 提取司机
        driver_codes = set(self.patterns["driver"].findall(log_content))
        for code in driver_codes:
            entities["drivers"][code] = {
                "code": code,
                "name": "",
                "vehicle": "",
                "tasks": [],
                "team": "",
            }

        # 提取司机名称
        for match in self.patterns["driver_name"].finditer(log_content):
            name = match.group(1).strip()
            # 尝试关联到最近出现的 driverCode

        # 提取站点
        stations = set(self.patterns["station"].findall(log_content))
        for station in stations:
            entities["stations"][station] = {"name": station, "tasks": []}

        # 提取车辆
        entities["vehicles"] = set(self.patterns["vehicle"].findall(log_content))

        # 提取车队
        entities["teams"] = set(self.patterns["team"].findall(log_content))

        return entities

    def _analyze_task_assignments(self, log_path: str, entities: dict) -> dict:
        """分析任务分配情况"""
        assignments = {
            "drivers_with_tasks": set(),
            "drivers_without_tasks": set(),
            "task_details": {},
            "station_tasks": {},
        }

        log_content = "\n".join(entities["raw_logs"][:50000])

        # 查找有任务的司机
        for driver in entities["drivers"]:
            # 检查是否有任务分配
            if f"司机 {driver} 任务" in log_content or f"driverCode={driver}" in log_content:
                # 检查是否有分配到的任务块
                if f"分配到的任务块" in log_content and driver in log_content:
                    assignments["drivers_with_tasks"].add(driver)
                else:
                    assignments["drivers_without_tasks"].add(driver)

        # 查找缺少线路编码的司机
        missing_route_pattern = re.compile(r"司机 ([a-zA-Z0-9._]+) 的方案缺少线路编码")
        assignments["drivers_missing_route"] = set(missing_route_pattern.findall(log_content))

        # 查找站点任务信息
        for station in entities["stations"]:
            if station in log_content:
                assignments["station_tasks"][station] = True

        return assignments

    def _generate_questions(
        self,
        entities: dict,
        assignments: dict
    ) -> list[GeneratedQuestion]:
        """基于实体和分配情况生成问题"""
        questions = []

        drivers = list(entities["drivers"].keys())
        stations = list(entities["stations"].keys())

        # 1. 生成司机未分配任务的问题
        for driver in assignments.get("drivers_without_tasks", []):
            questions.append(GeneratedQuestion(
                question=f"为什么没有给 {driver} 安排任务？",
                category="任务分配",
                entities={"driver": driver},
                answer_hint="需要检查司机的排班状态、可用时间、车辆匹配等因素",
                priority=5,
            ))

        # 2. 生成方案缺少线路编码的问题
        for driver in assignments.get("drivers_missing_route", []):
            questions.append(GeneratedQuestion(
                question=f"为什么 {driver} 的方案缺少线路编码？",
                category="异常情况",
                entities={"driver": driver},
                answer_hint="方案数据不完整，可能需要检查上游数据源",
                priority=4,
            ))

        # 3. 基于模板生成更多问题
        if len(drivers) >= 2:
            # 生成对比问题
            for i in range(min(5, len(drivers) // 2)):
                d1 = drivers[i * 2] if i * 2 < len(drivers) else drivers[0]
                d2 = drivers[i * 2 + 1] if i * 2 + 1 < len(drivers) else drivers[1]
                questions.append(GeneratedQuestion(
                    question=f"{d1} 和 {d2} 的任务分配有何差异？",
                    category="对比分析",
                    entities={"driver1": d1, "driver2": d2},
                    priority=2,
                ))

        # 4. 生成站点相关的问题
        if len(stations) >= 2:
            for driver in drivers[:5]:
                s1 = stations[0] if stations else "某站点"
                s2 = stations[1] if len(stations) > 1 else "另一站点"
                questions.append(GeneratedQuestion(
                    question=f"为什么给 {driver} 分发了 {s1} 的正向任务以及 {s2} 的逆向任务？",
                    category="任务分配",
                    entities={"driver": driver, "station1": s1, "station2": s2},
                    priority=3,
                ))

        # 5. 生成工作量均衡问题
        if assignments.get("drivers_with_tasks") and assignments.get("drivers_without_tasks"):
            questions.append(GeneratedQuestion(
                question="当天的任务分配是否满足工作量均衡原则？",
                category="资源约束",
                entities={},
                priority=3,
            ))

        return questions

    def _deduplicate(self, questions: list[GeneratedQuestion]) -> list[GeneratedQuestion]:
        """去重"""
        seen = set()
        result = []
        for q in questions:
            if q.question not in seen:
                seen.add(q.question)
                result.append(q)

        # 按优先级排序
        result.sort(key=lambda x: -x.priority)
        return result

    def save_questions(
        self,
        questions: list[GeneratedQuestion],
        output_path: str
    ) -> None:
        """保存问题到文件"""
        data = [q.to_dict() for q in questions]
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"已保存 {len(questions)} 个问题到 {output_path}")


def generate_questions_from_log(log_path: str, output_path: str | None = None, auto_save: bool = True) -> list[GeneratedQuestion]:
    """
    便捷函数：从日志生成问题

    Args:
        log_path: 日志文件路径
        output_path: 可选的输出路径，如果不指定则自动生成
        auto_save: 是否自动保存（默认 True）

    Returns:
        生成的问题列表
    """
    from datetime import datetime

    generator = QuestionGenerator()
    questions = generator.generate_from_log(log_path)

    if auto_save:
        if not output_path:
            # 自动生成保存路径
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_name = os.path.splitext(os.path.basename(log_path))[0]
            # 使用固定的保存目录（total_qa/data/questions）
            questions_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "data",
                "questions"
            )
            output_path = os.path.join(
                questions_dir,
                f"{timestamp}_{log_name}.json"
            )
        generator.save_questions(questions, output_path)

    return questions
