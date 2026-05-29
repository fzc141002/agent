"""
高级问题生成器 — 深度分析日志生成更精准的问题

基于日志的深度语义分析，生成更具有业务意义的问题。
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

from . import GeneratedQuestion

logger = logging.getLogger(__name__)


@dataclass
class DriverInfo:
    """司机信息"""
    code: str
    name: str = ""
    vehicle: str = ""
    team: str = ""
    tasks: list[dict] = field(default_factory=list)
    work_time: tuple[str, str] = ("", "")  # 开始时间, 结束时间
    has_route_issue: bool = False
    is_scheduled: bool = False
    has_tasks: bool = False  # 是否有任务


@dataclass
class TaskInfo:
    """任务信息"""
    task_id: str
    begin_station: str
    end_station: str
    begin_time: str = ""
    end_time: str = ""
    driver: str = ""
    direction: str = ""  # 正向/逆向/往返


@dataclass
class QuestionConfig:
    """问题生成配置"""
    generate_forward: bool = True  # 生成正向问题（为什么是A）
    generate_reverse: bool = True  # 生成反向问题（为什么不是B）
    generate_correct: bool = True  # 生成正确假设的问题
    generate_incorrect: bool = True  # 生成错误假设的问题


class AdvancedQuestionGenerator:
    """
    高级问题生成器

    深度分析日志，提取更详细的上下文信息，生成更精准的问题
    支持生成正向/反向问题，正确/错误假设的问题
    """

    def __init__(self, config: QuestionConfig | None = None):
        self.drivers: dict[str, DriverInfo] = {}
        self.tasks: dict[str, TaskInfo] = {}
        self.stations: dict[str, list[str]] = {}  # station -> list of task_ids
        self.config = config or QuestionConfig()

    def generate_from_log(self, log_path: str) -> list[GeneratedQuestion]:
        """从日志生成问题"""
        # 解析日志
        self._parse_log(log_path)

        # 生成各类问题
        questions = []
        questions.extend(self._generate_driver_assignment_questions())
        questions.extend(self._generate_route_questions())
        questions.extend(self._generate_comparison_questions())
        questions.extend(self._generate_workload_questions())
        questions.extend(self._generate_time_questions())

        # 去重排序
        return self._deduplicate(questions)

    def _parse_log(self, log_path: str):
        """解析日志文件"""
        with open(log_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 提取司机排班信息
        self._extract_driver_schedules(content)

        # 提取任务分配信息
        self._extract_task_assignments(content)

        # 提取异常信息
        self._extract_issues(content)

    def _extract_driver_schedules(self, content: str):
        """提取司机排班信息"""
        # 匹配 DriverDTO
        driver_pattern = re.compile(
            r"DriverDTO\(driverCode=([a-zA-Z0-9._]+),\s*"
            r"driverName=([^,)]+)"
        )
        for match in driver_pattern.finditer(content):
            code = match.group(1)
            name = match.group(2).strip()
            if code not in self.drivers:
                self.drivers[code] = DriverInfo(code=code, name=name, is_scheduled=True)
            else:
                self.drivers[code].name = name
                self.drivers[code].is_scheduled = True

        # 提取车辆信息
        vehicle_pattern = re.compile(
            r"DriverDTO\(driverCode=([a-zA-Z0-9._]+)[^)]*"
            r"vehicleNumberList=\[([^\]]*)\]"
        )
        for match in vehicle_pattern.finditer(content):
            code = match.group(1)
            vehicle = match.group(2).strip()
            if code in self.drivers and vehicle:
                self.drivers[code].vehicle = vehicle

    def _extract_task_assignments(self, content: str):
        """提取任务分配信息"""
        # 司机分配到的任务块
        assignment_pattern = re.compile(
            r"司机 ([a-zA-Z0-9._]+) 分配到的任务块ID列表: \[([^\]]+)\]"
        )
        for match in assignment_pattern.finditer(content):
            driver = match.group(1)
            task_ids = match.group(2).split(", ")
            if driver in self.drivers:
                self.drivers[driver].tasks = [{"task_id": t.strip()} for t in task_ids]

        # 提取站点信息
        station_pattern = re.compile(
            r"nodeName=([^,)]+(?:站|中心))"
        )
        for match in station_pattern.finditer(content):
            station = match.group(1)
            if station not in self.stations:
                self.stations[station] = []

        # 提取任务详情
        task_detail_pattern = re.compile(
            r"beginAddress=NodeAddressAlgoDTO\([^)]*nodeName=([^,)]+)[^)]*\),\s*"
            r"endAddress=NodeAddressAlgoDTO\([^)]*nodeName=([^,)]+)"
        )
        for i, match in enumerate(task_detail_pattern.finditer(content)):
            begin = match.group(1)
            end = match.group(2)
            task_id = f"task_{i}"
            self.tasks[task_id] = TaskInfo(
                task_id=task_id,
                begin_station=begin,
                end_station=end,
            )

    def _extract_issues(self, content: str):
        """提取异常信息"""
        # 方案缺少线路编码
        missing_route_pattern = re.compile(r"司机 ([a-zA-Z0-9._]+) 的方案缺少线路编码")
        for match in missing_route_pattern.finditer(content):
            driver = match.group(1)
            if driver in self.drivers:
                self.drivers[driver].has_route_issue = True

    def _generate_driver_assignment_questions(self) -> list[GeneratedQuestion]:
        """生成司机任务分配相关的问题"""
        questions = []

        # 分类司机
        drivers_without_tasks = [
            d for d in self.drivers.values()
            if d.is_scheduled and not d.tasks
        ]
        drivers_with_tasks = [
            d for d in self.drivers.values()
            if d.is_scheduled and d.tasks
        ]

        # 1. 正向问题（为什么是A）- 正确假设
        # 对于没有任务的司机，问"为什么没有任务"（这是正确的假设）
        if self.config.generate_forward and self.config.generate_correct:
            for driver in drivers_without_tasks:
                questions.append(GeneratedQuestion(
                    question=f"为什么没有给 {driver.code} 安排任务？",
                    category="任务分配-正向-正确",
                    entities={"driver": driver.code, "driver_name": driver.name},
                    answer_hint=self._get_no_task_hints(driver),
                    priority=5,
                ))

        # 2. 反向问题（为什么不是B）- 错误假设
        # 对于没有任务的司机，问"为什么分配了任务"（这是错误的假设）
        if self.config.generate_reverse and self.config.generate_incorrect:
            for driver in drivers_without_tasks[:3]:  # 限制数量
                questions.append(GeneratedQuestion(
                    question=f"为什么给 {driver.code} 分配了任务？",  # 错误假设
                    category="任务分配-反向-错误假设",
                    entities={"driver": driver.code, "driver_name": driver.name},
                    answer_hint=f"这是一个错误假设，实际上 {driver.code} 没有被分配任务",
                    priority=3,
                ))

        # 3. 正向问题 - 对于有任务的司机
        if self.config.generate_forward and self.config.generate_correct:
            for driver in drivers_with_tasks:
                # 分析任务涉及的站点
                stations = set()
                for task in driver.tasks:
                    if "begin_station" in task:
                        stations.add(task["begin_station"])
                    if "end_station" in task:
                        stations.add(task["end_station"])

                if len(stations) >= 2:
                    station_list = list(stations)[:3]
                    questions.append(GeneratedQuestion(
                        question=f"为什么给 {driver.code} 分配了多个站点的任务（{', '.join(station_list)}）？",
                        category="任务分配-正向-正确",
                        entities={"driver": driver.code, "stations": station_list},
                        priority=3,
                    ))

        # 4. 反向问题 - 对于有任务的司机，问为什么没有任务（错误假设）
        if self.config.generate_reverse and self.config.generate_incorrect:
            for driver in drivers_with_tasks[:3]:
                questions.append(GeneratedQuestion(
                    question=f"为什么没有给 {driver.code} 安排任务？",  # 错误假设
                    category="任务分配-反向-错误假设",
                    entities={"driver": driver.code},
                    answer_hint=f"这是一个错误假设，实际上 {driver.code} 已经被分配了 {len(driver.tasks)} 个任务",
                    priority=3,
                ))

        # 5. 对比问题 - 为什么A有任务而B没有
        if drivers_with_tasks and drivers_without_tasks:
            d1 = drivers_with_tasks[0]
            d2 = drivers_without_tasks[0]
            questions.append(GeneratedQuestion(
                question=f"为什么 {d1.code} 有任务而 {d2.code} 没有？",
                category="任务分配-对比",
                entities={"driver1": d1.code, "driver2": d2.code},
                priority=4,
            ))

        return questions

    def _generate_route_questions(self) -> list[GeneratedQuestion]:
        """生成路线规划相关的问题"""
        questions = []

        # 方案缺少线路编码的司机
        for driver in self.drivers.values():
            if driver.has_route_issue:
                questions.append(GeneratedQuestion(
                    question=f"为什么 {driver.code} 的方案缺少线路编码？",
                    category="异常情况",
                    entities={"driver": driver.code},
                    answer_hint="方案数据不完整，需要检查上游数据源或配置问题",
                    priority=4,
                ))

        return questions

    def _generate_comparison_questions(self) -> list[GeneratedQuestion]:
        """生成对比分析问题"""
        questions = []

        drivers_list = [d for d in self.drivers.values() if d.is_scheduled]

        if len(drivers_list) >= 2:
            # 找出任务量差异大的司机
            drivers_with_tasks = [d for d in drivers_list if d.tasks]
            drivers_without = [d for d in drivers_list if not d.tasks]

            if drivers_with_tasks and drivers_without:
                d1 = drivers_with_tasks[0]
                d2 = drivers_without[0]
                questions.append(GeneratedQuestion(
                    question=f"为什么 {d1.code} 有任务而 {d2.code} 没有？",
                    category="对比分析",
                    entities={"driver1": d1.code, "driver2": d2.code},
                    priority=4,
                ))

        return questions

    def _generate_workload_questions(self) -> list[GeneratedQuestion]:
        """生成工作量相关问题"""
        questions = []

        drivers_with_tasks = [d for d in self.drivers.values() if d.tasks]
        if drivers_with_tasks:
            # 计算任务量范围
            task_counts = [len(d.tasks) for d in drivers_with_tasks]
            if task_counts:
                max_tasks = max(task_counts)
                min_tasks = min(task_counts)
                if max_tasks > min_tasks * 2:
                    questions.append(GeneratedQuestion(
                        question="当天的任务分配是否存在工作量不均衡的问题？",
                        category="资源约束",
                        entities={},
                        answer_hint=f"任务量范围: {min_tasks} - {max_tasks}",
                        priority=3,
                    ))

        return questions

    def _generate_time_questions(self) -> list[GeneratedQuestion]:
        """生成时间安排相关问题"""
        questions = []

        # 检查时间安排是否合理
        for driver in self.drivers.values():
            if driver.work_time[0] and driver.tasks:
                questions.append(GeneratedQuestion(
                    question=f"{driver.code} 的任务时间安排是否在上班时间范围内？",
                    category="时间安排",
                    entities={"driver": driver.code},
                    priority=2,
                ))

        return questions

    def _get_no_task_hints(self, driver: DriverInfo) -> str:
        """获取没有任务的可能原因"""
        hints = []
        if not driver.vehicle:
            hints.append("司机没有绑定车辆")
        if not driver.is_scheduled:
            hints.append("司机没有排班")
        if driver.has_route_issue:
            hints.append("方案存在问题（缺少线路编码）")

        return "；".join(hints) if hints else "需要进一步检查司机状态和任务匹配条件"

    def _deduplicate(self, questions: list[GeneratedQuestion]) -> list[GeneratedQuestion]:
        """去重并排序"""
        seen = set()
        result = []
        for q in questions:
            if q.question not in seen:
                seen.add(q.question)
                result.append(q)

        result.sort(key=lambda x: -x.priority)
        return result

    def save_questions(
        self,
        questions: list[GeneratedQuestion],
        output_path: str
    ) -> None:
        """保存问题到文件"""
        import json
        data = [q.to_dict() for q in questions]
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"已保存 {len(questions)} 个问题到 {output_path}")


def generate_advanced_questions(
    log_path: str,
    output_path: str | None = None,
    auto_save: bool = True,
    config: QuestionConfig | None = None,
) -> list[GeneratedQuestion]:
    """
    便捷函数：生成高级问题

    Args:
        log_path: 日志文件路径
        output_path: 可选的输出路径，如果不指定则自动生成
        auto_save: 是否自动保存（默认 True）
        config: 问题生成配置，控制正向/反向、正确/错误假设

    Returns:
        生成的问题列表
    """
    from datetime import datetime

    generator = AdvancedQuestionGenerator(config=config)
    questions = generator.generate_from_log(log_path)

    if auto_save:
        if not output_path:
            # 自动生成保存路径
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_name = os.path.splitext(os.path.basename(log_path))[0]
            # 使用固定的保存目录
            questions_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "data",
                "questions"
            )
            output_path = os.path.join(
                questions_dir,
                f"{timestamp}_{log_name}_advanced.json"
            )
        generator.save_questions(questions, output_path)

    return questions
