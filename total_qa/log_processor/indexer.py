"""
日志索引器

为解析后的实体建立索引，支持快速检索
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from total_qa.log_processor.parser import LogParser, ParsedEntity
from total_qa.log_processor.entity_types import ENTITY_TYPE_REGISTRY

logger = logging.getLogger(__name__)


@dataclass
class EntityIndex:
    """实体索引"""
    # 按实体ID索引: entity_id -> [entities] (支持多条记录)
    by_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    # 按字段值索引: field_name -> value -> [entity_keys]
    # entity_key 是复合键，格式为 "entity_id::scheduleDate" 或 "entity_id"
    by_field: dict[str, dict[str, list[str]]] = field(default_factory=dict)

    # 原始实体列表
    entities: list[dict[str, Any]] = field(default_factory=list)

    # 复合键到实体的映射
    by_key: dict[str, dict[str, Any]] = field(default_factory=dict)


class LogIndexer:
    """
    日志索引器

    为解析后的日志建立索引，支持：
    1. 按 ID 精确查询
    2. 按字段值查询
    3. 全文搜索
    """

    def __init__(self):
        self._indexes: dict[str, EntityIndex] = {}  # entity_type -> EntityIndex
        self._parser = LogParser()

    def build_index(self, log_path: str) -> dict[str, int]:
        """
        构建索引

        Args:
            log_path: 日志文件路径

        Returns:
            各类型实体数量统计
        """
        logger.info(f"开始构建索引: {log_path}")

        # 解析日志
        entities = list(self._parser.parse_file_iter(log_path))

        # 建立 groupCode -> workTime1Json 映射
        group_time_map: dict[str, dict] = {}
        for entity in entities:
            if entity.entity_type in ["work_group", "driver"]:
                code = entity.fields.get("groupCode")
                work_time = entity.fields.get("workTime1Json")
                if code and work_time and code not in group_time_map:
                    group_time_map[code] = work_time

        # 给相同 groupCode 的实体补充 workTime1Json
        for entity in entities:
            if entity.entity_type in ["work_group", "driver"]:
                code = entity.fields.get("groupCode")
                if code and code in group_time_map and not entity.fields.get("workTime1Json"):
                    entity.fields["workTime1Json"] = group_time_map[code]

        # 按类型分组并索引
        counts: dict[str, int] = {}

        for entity in entities:
            entity_type = entity.entity_type

            if entity_type not in self._indexes:
                self._indexes[entity_type] = EntityIndex()

            index = self._indexes[entity_type]

            # 存储实体
            entity_data = {
                "entity_id": entity.entity_id,
                "entity_type": entity.entity_type,
                "line_number": entity.line_number,
                "fields": entity.fields,
            }
            index.entities.append(entity_data)

            # 生成复合键 (entity_id + scheduleDate 或 entity_id)
            schedule_date = entity.fields.get("scheduleDate", "")
            entity_key = f"{entity.entity_id}::{schedule_date}" if schedule_date else entity.entity_id

            # 按复合键索引
            index.by_key[entity_key] = entity_data

            # 按 ID 索引 (支持多条记录)
            if entity.entity_id not in index.by_id:
                index.by_id[entity.entity_id] = []
            index.by_id[entity.entity_id].append(entity_data)

            # 按字段索引
            for field_name, field_value in entity.fields.items():
                if field_name not in index.by_field:
                    index.by_field[field_name] = {}

                value_str = str(field_value) if field_value else "null"
                if value_str not in index.by_field[field_name]:
                    index.by_field[field_name][value_str] = []
                # 使用复合键
                if entity_key not in index.by_field[field_name][value_str]:
                    index.by_field[field_name][value_str].append(entity_key)

            counts[entity_type] = counts.get(entity_type, 0) + 1

        logger.info(f"索引构建完成: {counts}")
        return counts

    def query(
        self,
        entity_type: str,
        field_name: str | None = None,
        field_value: str | None = None,
        entity_id: str | None = None,
        schedule_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        查询实体

        Args:
            entity_type: 实体类型
            field_name: 字段名 (可选)
            field_value: 字段值 (可选)
            entity_id: 实体ID (可选)
            schedule_date: 排班日期 (可选，用于区分同一司机的多条记录)

        Returns:
            匹配的实体列表
        """
        if entity_type not in self._indexes:
            return []

        index = self._indexes[entity_type]

        # 按 ID + scheduleDate 查询 (精确匹配某一天)
        if entity_id and schedule_date:
            entity_key = f"{entity_id}::{schedule_date}"
            entity = index.by_key.get(entity_key)
            return [entity] if entity else []

        # 按 ID 查询 (返回该实体的所有记录)
        if entity_id:
            entities = index.by_id.get(entity_id, [])
            return entities if isinstance(entities, list) else [entities]

        # 按字段查询
        if field_name and field_value is not None:
            if field_name not in index.by_field:
                return []
            value_str = str(field_value) if field_value else "null"
            entity_keys = index.by_field[field_name].get(value_str, [])
            return [index.by_key[key] for key in entity_keys if key in index.by_key]

        # 返回全部
        return index.entities

    def search(self, keyword: str, entity_type: str | None = None) -> list[dict[str, Any]]:
        """
        全文搜索

        Args:
            keyword: 搜索关键词
            entity_type: 限定实体类型 (可选)

        Returns:
            匹配的实体列表
        """
        results: list[dict[str, Any]] = []
        keyword_lower = keyword.lower()

        types_to_search = [entity_type] if entity_type else list(self._indexes.keys())

        for etype in types_to_search:
            if etype not in self._indexes:
                continue

            for entity in self._indexes[etype].entities:
                # 在字段值中搜索
                for field_value in entity.get("fields", {}).values():
                    if field_value and keyword_lower in str(field_value).lower():
                        results.append(entity)
                        break

        return results

    def get_stats(self) -> dict[str, Any]:
        """获取索引统计信息"""
        stats = {}
        for entity_type, index in self._indexes.items():
            stats[entity_type] = {
                "total_entities": len(index.entities),
                "unique_ids": len(index.by_id),
                "indexed_fields": list(index.by_field.keys()),
            }
        return stats

    def save_index(self, output_path: str) -> str:
        """保存索引到文件"""
        data = {}
        for entity_type, index in self._indexes.items():
            data[entity_type] = {
                "by_id": index.by_id,
                "by_field": index.by_field,
            }

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"索引已保存: {output_path}")
        return output_path

    def load_index(self, index_path: str) -> None:
        """从文件加载索引"""
        with open(index_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for entity_type, index_data in data.items():
            index = EntityIndex()
            index.by_id = index_data.get("by_id", {})
            index.by_field = index_data.get("by_field", {})
            index.entities = list(index.by_id.values())
            self._indexes[entity_type] = index

        logger.info(f"索引已加载: {index_path}")


def build_log_index(log_path: str, output_dir: str) -> tuple[LogIndexer, str]:
    """
    构建日志索引并保存

    Args:
        log_path: 日志文件路径
        output_dir: 输出目录

    Returns:
        (索引器, 索引文件路径)
    """
    indexer = LogIndexer()
    indexer.build_index(log_path)

    # 保存索引
    log_name = os.path.basename(log_path).replace(".log", "")
    index_path = os.path.join(output_dir, f"{log_name}_index.json")
    indexer.save_index(index_path)

    return indexer, index_path
