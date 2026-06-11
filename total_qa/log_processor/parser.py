"""
日志解析器

解析调度系统日志，提取结构化实体数据
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterator

from total_qa.log_processor.entity_types import ENTITY_TYPE_REGISTRY, EntityTypeConfig

logger = logging.getLogger(__name__)


@dataclass
class LogEntry:
    """单条日志记录"""
    timestamp: datetime
    level: str
    trace_id: str
    class_name: str
    message: str
    raw_line: str

    # 解析出的实体
    entities: dict[str, list[dict]] = field(default_factory=dict)


@dataclass
class ParsedEntity:
    """解析出的实体"""
    entity_type: str
    entity_id: str
    fields: dict[str, Any]
    source_line: str
    line_number: int


class LogParser:
    """
    日志解析器

    解析调度系统日志，提取关键实体
    """

    # 日志行正则 (格式: 2026-05-26 20:44:54.230|INFO|V2|trace_id|...)
    LOG_PATTERN = re.compile(
        r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})\|"  # timestamp
        r"(\w+)\|"  # level
        r"V2\|"  # version
        r"([^|]+)\|"  # trace_id
        r".*?\|"  # skip fields
        r"([a-zA-Z0-9_.]+) - "  # class name
        r"(.*)$"  # message
    )

    def __init__(self):
        self._entity_patterns: dict[str, re.Pattern] = {}
        self._build_patterns()

    def _build_patterns(self):
        """构建各实体类型的正则模式"""
        for entity_type, config in ENTITY_TYPE_REGISTRY.items():
            # 匹配 DTO(...) 格式
            pattern = re.escape(config.dto_pattern)
            self._entity_patterns[entity_type] = re.compile(pattern)

    def parse_file(
        self,
        log_path: str,
        entity_types: list[str] | None = None,
        max_lines: int | None = None,
    ) -> list[ParsedEntity]:
        """
        解析日志文件

        Args:
            log_path: 日志文件路径
            entity_types: 要提取的实体类型 (None 表示全部)
            max_lines: 最大解析行数 (None 表示全部)

        Returns:
            解析出的实体列表
        """
        entities: list[ParsedEntity] = []
        target_types = entity_types or list(ENTITY_TYPE_REGISTRY.keys())

        with open(log_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                if max_lines and line_num > max_lines:
                    break

                # 解析单行
                parsed = self._parse_line(line, line_num, target_types)
                entities.extend(parsed)

        logger.info(f"解析完成: {len(entities)} 个实体")
        return entities

    def parse_file_iter(
        self,
        log_path: str,
        entity_types: list[str] | None = None,
    ) -> Iterator[ParsedEntity]:
        """
        迭代式解析日志文件 (适用于大文件)

        Args:
            log_path: 日志文件路径
            entity_types: 要提取的实体类型

        Yields:
            ParsedEntity
        """
        target_types = entity_types or list(ENTITY_TYPE_REGISTRY.keys())

        with open(log_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                for entity in self._parse_line(line, line_num, target_types):
                    yield entity

    def _parse_line(
        self,
        line: str,
        line_num: int,
        target_types: list[str],
    ) -> list[ParsedEntity]:
        """解析单行日志"""
        entities = []

        for entity_type in target_types:
            config = ENTITY_TYPE_REGISTRY.get(entity_type)
            if not config:
                continue

            # 特殊处理 driver_mileage（非 DTO 格式）
            if entity_type == "driver_mileage":
                parsed = self._extract_driver_mileage(line, line_num)
                if parsed:
                    entities.append(parsed)
                continue

            # 特殊处理 driver_assignment（非 DTO 格式）
            if entity_type == "driver_assignment":
                parsed = self._extract_driver_assignment(line, line_num)
                if parsed:
                    entities.append(parsed)
                continue

            pattern = self._entity_patterns[entity_type]
            if pattern.search(line):
                # 找到匹配，提取实体字段
                parsed = self._extract_entity(line, line_num, entity_type, config)
                if parsed:
                    entities.extend(parsed)

        return entities

    def _extract_entity(
        self,
        line: str,
        line_num: int,
        entity_type: str,
        config: EntityTypeConfig,
    ) -> list[ParsedEntity]:
        """从日志行中提取实体字段"""
        entities = []

        # 找到所有匹配的 DTO 块
        dto_start = config.dto_pattern
        start_idx = 0

        while True:
            idx = line.find(dto_start, start_idx)
            if idx == -1:
                break

            # 提取 DTO 内容 (匹配括号)
            try:
                content = self._extract_dto_content(line, idx + len(dto_start) - 1)
                if content:
                    # 解析字段
                    fields = self._parse_dto_fields(content)
                    # 提取嵌套字段
                    fields = self._extract_nested_fields(fields, entity_type)
                    if fields:
                        entity_id = self._get_entity_id(fields, entity_type)
                        entities.append(ParsedEntity(
                            entity_type=entity_type,
                            entity_id=entity_id,
                            fields=fields,
                            source_line=line[:500],  # 截断
                            line_number=line_num,
                        ))
            except Exception as e:
                logger.debug(f"解析实体失败: {e}")

            start_idx = idx + len(dto_start)

        return entities

    def _extract_nested_fields(self, fields: dict[str, Any], entity_type: str) -> dict[str, Any]:
        """
        从嵌套 DTO 字符串中提取关键信息

        例如: driverSchedule=DriverScheduleDTO(scheduleDate=2026-05-26, workGroup=WorkGroupDTO(groupName=休息))
        提取出: scheduleDate=2026-05-26, groupName=休息
        """
        result = dict(fields)

        # 定义嵌套字段提取规则
        nested_rules = {
            "driver": [
                # driverSchedule.scheduleDate -> scheduleDate
                (r"scheduleDate=(\d{4}-\d{2}-\d{2})", "scheduleDate"),
                # workGroup.groupName -> groupName (班次名称)
                (r"groupName=(\S+?)(?:,|\)|$)", "groupName"),
                # workGroup.groupCode -> groupCode
                (r"groupCode=(\S+?)(?:,|\)|$)", "groupCode"),
                # attendanceStatus
                (r"attendanceStatus=(\d+)", "attendanceStatus"),
                # workGroup.startTime -> startTime (上班时间，格式如 1D04:00 表示第1天04:00)
                (r"startTime=(\dD\d{2}:\d{2})", "startTime"),
                # workGroup.endTime -> endTime (下班时间，格式如 1D19:30 表示第1天19:30)
                (r"endTime=(\dD\d{2}:\d{2})", "endTime"),
            ],
            "task": [
                (r"nodeCode=(\w+)", "nodeCode"),
                (r"nodeName=([^,\)]+)", "nodeName"),
            ],
            "work_group": [],
        }

        rules = nested_rules.get(entity_type, [])

        for field_name, field_value in fields.items():
            if not isinstance(field_value, str):
                continue

            for pattern, target_field in rules:
                match = re.search(pattern, field_value)
                if match and target_field not in result:
                    result[target_field] = match.group(1)

        # 特殊处理 workTime1Json (JSON 可能包含嵌套结构)
        for field_name, field_value in fields.items():
            if not isinstance(field_value, str):
                continue
            if "workTime1Json=" in field_value:
                json_value = self._extract_json_field(field_value, "workTime1Json")
                if json_value:
                    result["workTime1Json"] = json_value

        return result

    def _extract_json_field(self, text: str, field_name: str) -> dict | None:
        """从文本中提取 JSON 字段值"""
        # 找到字段开始位置
        start_marker = f"{field_name}={{"
        start_idx = text.find(start_marker)
        if start_idx == -1:
            return None

        # 从 { 开始匹配
        brace_start = start_idx + len(field_name) + 1  # 指向 {
        depth = 0
        json_end = brace_start

        for i in range(brace_start, len(text)):
            char = text[i]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    json_end = i + 1
                    break

        if json_end > brace_start:
            json_str = text[brace_start:json_end]  # 只包含 { }
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                return None

        return None

    def _extract_dto_content(self, line: str, start_idx: int) -> str | None:
        """提取 DTO 括号内的内容"""
        if line[start_idx] != "(":
            return None

        depth = 0  # 括号深度
        brace_depth = 0  # 花括号深度 (JSON)
        idx = start_idx
        content_chars = []

        while idx < len(line):
            char = line[idx]
            if char == "(" and brace_depth == 0:
                depth += 1
                if depth > 1:  # 不记录第一个 (
                    content_chars.append(char)
            elif char == ")" and brace_depth == 0:
                depth -= 1
                if depth == 0:
                    break
                content_chars.append(char)
            elif char == "{":
                brace_depth += 1
                content_chars.append(char)
            elif char == "}":
                brace_depth -= 1
                content_chars.append(char)
            else:
                if depth > 0:
                    content_chars.append(char)
            idx += 1

        return "".join(content_chars) if depth == 0 else None

    def _parse_dto_fields(self, content: str) -> dict[str, Any]:
        """
        解析 DTO 字段

        格式: fieldName=value, fieldName2=value2, ...
        注意: value 可能包含嵌套的 DTO 或 JSON
        """
        fields: dict[str, Any] = {}
        current_field = ""
        current_value = ""
        depth = 0
        in_value = False
        in_json = False

        i = 0
        while i < len(content):
            char = content[i]

            if char == "=" and depth == 0 and not in_value:
                in_value = True
                i += 1
                continue
            elif char == "(" and not in_json:
                depth += 1
                if in_value:
                    current_value += char
            elif char == ")" and not in_json:
                depth -= 1
                if in_value:
                    current_value += char
            elif char == "{" and in_value:
                in_json = True
                current_value += char
            elif char == "}" and in_json:
                current_value += char
                in_json = False
            elif char == "," and depth == 0 and not in_json:
                # 字段结束
                if current_field.strip():
                    fields[current_field.strip()] = self._clean_value(current_value.strip())
                current_field = ""
                current_value = ""
                in_value = False
            else:
                if in_value:
                    current_value += char
                else:
                    current_field += char

            i += 1

        # 最后一个字段
        if current_field.strip():
            fields[current_field.strip()] = self._clean_value(current_value.strip())

        return fields

    def _clean_value(self, value: str) -> Any:
        """清理字段值"""
        # 移除嵌套 DTO 的内容，只保留类型名
        if "(" in value and value.endswith(")"):
            # 简化处理：返回原始字符串
            return value

        # 尝试转换类型
        if value.lower() == "null":
            return None
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False

        # 尝试解析 JSON (用于 workTime1Json 等字段)
        if value.startswith("{") and value.endswith("}"):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                pass

        # 尝试数字
        try:
            if "." in value:
                return float(value)
            return int(value)
        except ValueError:
            pass

        return value

    def _get_entity_id(self, fields: dict[str, Any], entity_type: str) -> str:
        """获取实体的唯一标识"""
        id_fields = {
            "driver": "driverCode",
            "task": "proposalCode",
            "resource": "carrierCode",
            "work_group": "groupCode",
            "node": "nodeCode",
            "need": "transNeedCode",
            "driver_mileage": "driverCode",
            "driver_assignment": "driverCode",
        }
        id_field = id_fields.get(entity_type, "id")
        return str(fields.get(id_field, "unknown"))

    def _extract_driver_mileage(self, line: str, line_num: int) -> ParsedEntity | None:
        """
        从日志行中提取司机累积里程信息

        格式: xxx司机的累积里程为727.0 出勤天数为4 日均累积里程 181
        """
        # 匹配模式：司机编码 + 累积里程 + 出勤天数 + 日均里程
        pattern = re.compile(
            r"(\w+)司机的累积里程为([\d.]+)\s+出勤天数为(\d+)\s+日均累积里程\s+([\d.]+)"
        )
        match = pattern.search(line)
        if match:
            driver_code = match.group(1)
            cumulative_mileage = float(match.group(2))
            work_days = int(match.group(3))
            daily_avg = float(match.group(4))

            return ParsedEntity(
                entity_type="driver_mileage",
                entity_id=driver_code,
                fields={
                    "driverCode": driver_code,
                    "cumulativeMileage": cumulative_mileage,
                    "workDays": work_days,
                    "dailyAvgMileage": daily_avg,
                },
                source_line=line[:500],
                line_number=line_num,
            )
        return None

    def _extract_driver_assignment(self, line: str, line_num: int) -> ParsedEntity | None:
        """
        从日志行中提取司机任务分配信息

        格式: 司机 xxx 任务数量 x 累积里程xxx 出勤天数x 日均里程xxx 本次分配任务总里程 xxx
        """
        # 匹配模式
        pattern = re.compile(
            r"司机\s+(\w+)\s+任务数量\s+(\d+)\s+累积里程([\d.]+)\s+出勤天数(\d+)\s+日均里程([\d.]+)\s+本次分配任务总里程\s+([\d.]+)"
        )
        match = pattern.search(line)
        if match:
            driver_code = match.group(1)
            task_count = int(match.group(2))
            cumulative_mileage = float(match.group(3))
            work_days = int(match.group(4))
            daily_avg = float(match.group(5))
            assigned_mileage = float(match.group(6))

            return ParsedEntity(
                entity_type="driver_assignment",
                entity_id=driver_code,
                fields={
                    "driverCode": driver_code,
                    "taskCount": task_count,
                    "cumulativeMileage": cumulative_mileage,
                    "workDays": work_days,
                    "dailyAvgMileage": daily_avg,
                    "assignedMileage": assigned_mileage,
                },
                source_line=line[:500],
                line_number=line_num,
            )
        return None


def parse_log_to_json(
    log_path: str,
    output_path: str,
    entity_types: list[str] | None = None,
) -> str:
    """
    解析日志并保存为 JSON 文件

    Args:
        log_path: 日志文件路径
        output_path: 输出 JSON 路径
        entity_types: 要提取的实体类型

    Returns:
        输出文件路径
    """
    parser = LogParser()
    entities = parser.parse_file(log_path, entity_types)

    # 按类型分组
    grouped: dict[str, list[dict]] = {}
    for entity in entities:
        if entity.entity_type not in grouped:
            grouped[entity.entity_type] = []
        grouped[entity.entity_type].append({
            "entity_id": entity.entity_id,
            "line_number": entity.line_number,
            "fields": entity.fields,
        })

    # 建立 groupCode -> workTime1Json 映射
    group_time_map: dict[str, dict] = {}
    for item in grouped.get("work_group", []):
        code = item["fields"].get("groupCode")
        work_time = item["fields"].get("workTime1Json")
        if code and work_time and code not in group_time_map:
            group_time_map[code] = work_time

    # 给所有相同 groupCode 的实体补充 workTime1Json
    for entity_type in ["work_group", "driver"]:
        for item in grouped.get(entity_type, []):
            code = item["fields"].get("groupCode")
            if code and code in group_time_map and not item["fields"].get("workTime1Json"):
                item["fields"]["workTime1Json"] = group_time_map[code]

    # 去重
    for entity_type in grouped:
        seen = set()
        unique = []
        for item in grouped[entity_type]:
            if item["entity_id"] not in seen:
                seen.add(item["entity_id"])
                unique.append(item)
        grouped[entity_type] = unique

    # 保存
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(grouped, f, ensure_ascii=False, indent=2)

    logger.info(f"已保存到 {output_path}")
    return output_path
