"""
原子工具层 (Meta Tools)

每个原子工具是一个独立的数据查询或操作功能单元。
工具可以单独使用，也可以被思维模板组合调用。

设计原则:
1. 单一职责: 每个工具只做一件事
2. 明确输入输出: 工具的输入参数和返回结果清晰定义
3. 可组合性: 工具之间可以串联，前一个工具的输出可以作为后一个工具的输入
4. 无状态: 工具本身不维护状态，只依赖输入参数和数据源

工具分类:
- 查询类: 根据条件查询实体数据
- 提取类: 从数据中提取特定字段
- 统计类: 对数据进行聚合统计
- 排序类: 对数据进行排序
- 推理类: 基于数据进行推理判断
"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)


class ToolCategory(Enum):
    """工具类别"""
    QUERY = "query"       # 查询类
    EXTRACT = "extract"   # 提取类
    AGGREGATE = "aggregate"  # 统计类
    SORT = "sort"         # 排序类
    INFERENCE = "inference"  # 推理类


@dataclass
class ToolParameter:
    """工具参数定义"""
    name: str              # 参数名
    type: str              # 参数类型: string, number, list, object
    required: bool = True  # 是否必需
    description: str = ""  # 参数描述
    default: Any = None    # 默认值
    examples: list[Any] = field(default_factory=list)  # 示例值


@dataclass
class ToolResult:
    """工具执行结果"""
    success: bool          # 是否成功
    data: Any = None       # 返回数据
    error: str = ""        # 错误信息
    summary: str = ""      # 结果摘要（用于展示）
    metadata: dict = field(default_factory=dict)  # 元数据


class MetaTool(ABC):
    """
    原子工具基类

    每个工具需要定义:
    - tool_id: 唯一标识
    - name: 工具名称
    - description: 工具描述
    - category: 工具类别
    - parameters: 参数列表
    - returns: 返回值说明
    """

    @property
    @abstractmethod
    def tool_id(self) -> str:
        """工具唯一标识"""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """工具名称"""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """工具描述"""
        pass

    @property
    def category(self) -> ToolCategory:
        """工具类别"""
        return ToolCategory.QUERY

    @property
    @abstractmethod
    def parameters(self) -> list[ToolParameter]:
        """参数定义"""
        pass

    @property
    def returns(self) -> str:
        """返回值说明"""
        return "查询结果"

    @property
    def examples(self) -> list[str]:
        """使用示例"""
        return []

    @abstractmethod
    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        """
        执行工具

        Args:
            params: 工具参数
            context: 执行上下文（包含数据源等）

        Returns:
            ToolResult: 执行结果
        """
        pass

    def validate_params(self, params: dict) -> tuple[bool, str]:
        """验证参数"""
        for p in self.parameters:
            if p.required and p.name not in params:
                return False, f"缺少必需参数: {p.name}"
        return True, ""

    def to_dict(self) -> dict:
        """序列化为字典（供 LLM 选择使用）"""
        return {
            "tool_id": self.tool_id,
            "name": self.name,
            "description": self.description,
            "category": self.category.value,
            "parameters": [
                {
                    "name": p.name,
                    "type": p.type,
                    "required": p.required,
                    "description": p.description,
                }
                for p in self.parameters
            ],
            "returns": self.returns,
            "examples": self.examples,
        }


@dataclass
class ToolContext:
    """
    工具执行上下文

    包含执行工具所需的环境信息
    """
    indexer: Any  # LogIndexer 实例
    carrier_team: str = ""
    date: str = ""
    # 上一步工具的输出（用于工具链）
    previous_result: ToolResult | None = None
    # 所有中间结果
    all_results: dict[str, ToolResult] = field(default_factory=dict)
    # 原始问题
    original_question: str = ""
    # 变量绑定
    variables: dict = field(default_factory=dict)


# ============== 具体工具实现 ==============

class QueryDriverByName(MetaTool):
    """根据司机姓名查询司机信息"""

    @property
    def tool_id(self) -> str:
        return "query_driver_by_name"

    @property
    def name(self) -> str:
        return "根据姓名查询司机"

    @property
    def description(self) -> str:
        return "根据司机的中文姓名查询司机的详细信息，包括编码、班次、状态等"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.QUERY

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="driverName",
                type="string",
                required=True,
                description="司机的中文姓名",
                examples=["张士成", "高保林", "庞天旺"],
            )
        ]

    @property
    def returns(self) -> str:
        return "司机信息字典，包含 driverCode, driverName, groupName, attendanceStatus 等字段"

    @property
    def examples(self) -> list[str]:
        return ["查询司机 张士成", "查询 高保林 的信息"]

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        driver_name = params.get("driverName")
        if not driver_name:
            return ToolResult(success=False, error="缺少司机姓名")

        # 从索引中查询
        drivers = context.indexer.query("driver")
        for d in drivers:
            if d.get("fields", {}).get("driverName") == driver_name:
                fields = d.get("fields", {})
                return ToolResult(
                    success=True,
                    data=fields,
                    summary=f"找到司机: {fields.get('driverName')} ({fields.get('driverCode')})",
                    metadata={"entity_type": "driver"}
                )

        return ToolResult(
            success=False,
            error=f"未找到司机: {driver_name}",
            summary=f"未找到司机: {driver_name}"
        )


class QueryDriver(MetaTool):
    """查询司机信息（支持姓名或编码）"""

    @property
    def tool_id(self) -> str:
        return "query_driver"

    @property
    def name(self) -> str:
        return "查询司机信息"

    @property
    def description(self) -> str:
        return "根据司机的中文姓名或英文编码查询司机详细信息。自动识别输入类型：中文姓名（如 高保林）或英文编码（如 gaobaolin1）"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.QUERY

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="driver",
                type="string",
                required=True,
                description="司机的中文姓名或英文编码",
                examples=["高保林", "gaobaolin1", "张士成", "zhangshicheng"],
            ),
            ToolParameter(
                name="scheduleDate",
                type="string",
                required=False,
                description="排班日期（格式 YYYY-MM-DD），用于获取指定日期的排班信息",
                examples=["2026-05-26"],
            )
        ]

    @property
    def returns(self) -> str:
        return "司机信息字典，包含 driverCode, driverName, groupName, attendanceStatus, scheduleDate 等字段"

    @property
    def examples(self) -> list[str]:
        return ["查询司机 高保林", "查询司机 gaobaolin1 的信息", "高保林今天排班"]

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        driver = params.get("driver")
        schedule_date = params.get("scheduleDate") or context.date
        original_input = driver  # 保存原始输入

        if not driver:
            return ToolResult(success=False, error="缺少司机姓名或编码")

        # 判断是中文姓名还是英文编码
        is_name = any('一' <= c <= '鿿' for c in driver)

        if is_name:
            # 中文姓名转换为拼音编码
            driver_code = self._name_to_code(driver)
            if driver_code:
                driver = driver_code
                is_name = False
                logger.info(f"姓名转编码: {params.get('driver')} -> {driver}")

        if schedule_date:
            # 按日期查询
            drivers = context.indexer.query("driver", schedule_date=schedule_date)
        else:
            drivers = context.indexer.query("driver")

        # 收集所有匹配的司机（支持模糊匹配多结果）
        exact_matches = []  # 精确匹配
        prefix_matches = []  # 前缀匹配

        for d in drivers:
            fields = d.get("fields", {})
            if is_name:
                # 中文姓名匹配（精确）
                if fields.get("driverName") == original_input:
                    exact_matches.append(d)
            else:
                # 英文编码匹配
                code = fields.get("driverCode", "")
                if code == driver:
                    exact_matches.append(d)
                elif code.startswith(driver):
                    prefix_matches.append(d)

        # 优先使用精确匹配
        matched = exact_matches if exact_matches else prefix_matches

        if not matched:
            input_type = "姓名" if is_name else "编码"
            return ToolResult(
                success=False,
                error=f"未找到司机({input_type}): {original_input}",
                summary=f"未找到司机: {original_input}"
            )

        # 单个匹配：返回单个结果（保持兼容）
        if len(matched) == 1:
            fields = matched[0].get("fields", {})
            matched_code = fields.get("driverCode", "")
            if matched_code != driver and matched_code.startswith(driver):
                logger.info(f"模糊匹配: {driver} -> {matched_code}")
            return ToolResult(
                success=True,
                data=fields,
                summary=f"找到司机: {fields.get('driverName')} ({fields.get('driverCode')})",
                metadata={"entity_type": "driver"}
            )

        # 多个匹配：返回所有结果列表
        logger.info(f"模糊匹配到 {len(matched)} 个司机: {original_input}")
        results = []
        for d in matched:
            fields = d.get("fields", {})
            results.append({
                "driverCode": fields.get("driverCode"),
                "driverName": fields.get("driverName"),
                "groupName": fields.get("groupName"),
                "attendanceStatus": fields.get("attendanceStatus"),
                "scheduleDate": fields.get("scheduleDate"),
            })

        return ToolResult(
            success=True,
            data={"drivers": results, "count": len(results), "is_multiple": True},
            summary=f"找到 {len(results)} 个匹配的司机",
            metadata={"entity_type": "driver", "multiple": True}
        )

    def _name_to_code(self, name: str) -> str | None:
        """将中文姓名转换为拼音编码"""
        try:
            from pypinyin import pinyin, Style
            pinyin_list = pinyin(name, style=Style.NORMAL)
            return ''.join([p[0] for p in pinyin_list])
        except ImportError:
            logger.warning("pypinyin 未安装，无法转换姓名")
            return None
        except Exception as e:
            logger.warning(f"姓名转拼音失败: {e}")
            return None


class QueryDriverByCode(MetaTool):
    """根据司机编码查询司机信息"""

    @property
    def tool_id(self) -> str:
        return "query_driver_by_code"

    @property
    def name(self) -> str:
        return "根据编码查询司机"

    @property
    def description(self) -> str:
        return "根据司机的英文编码（如 gaobaolin1）查询司机的详细信息，包括排班状态"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.QUERY

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="driverCode",
                type="string",
                required=True,
                description="司机的英文编码",
                examples=["gaobaolin1", "zhangdongxu41", "pangtianwang"],
            ),
            ToolParameter(
                name="scheduleDate",
                type="string",
                required=False,
                description="排班日期（格式 YYYY-MM-DD），用于获取指定日期的排班信息",
                examples=["2026-05-26"],
            )
        ]

    @property
    def returns(self) -> str:
        return "司机信息字典，包含 scheduleDate, groupName（班次/休息）等字段"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        driver_code = params.get("driverCode")
        schedule_date = params.get("scheduleDate") or context.date  # 使用传入日期或上下文日期

        if not driver_code:
            return ToolResult(success=False, error="缺少司机编码")

        # 如果有日期，按日期精确查询
        if schedule_date:
            drivers = context.indexer.query(
                "driver",
                entity_id=driver_code,
                schedule_date=schedule_date
            )
        else:
            drivers = context.indexer.query("driver", "driverCode", driver_code)

        if drivers:
            # 如果有日期，找到匹配日期的记录
            if schedule_date:
                for d in drivers:
                    if d.get("fields", {}).get("scheduleDate") == schedule_date:
                        fields = d.get("fields", {})
                        group_name = fields.get("groupName", "")
                        return ToolResult(
                            success=True,
                            data=fields,
                            summary=f"找到司机: {fields.get('driverName')} ({fields.get('driverCode')}), 排班: {group_name}",
                            metadata={"entity_type": "driver", "schedule_date": schedule_date}
                        )
            # 没有日期，返回第一条记录
            fields = drivers[0].get("fields", {})
            return ToolResult(
                success=True,
                data=fields,
                summary=f"找到司机: {fields.get('driverName')} ({fields.get('driverCode')})",
                metadata={"entity_type": "driver"}
            )

        return ToolResult(
            success=False,
            error=f"未找到司机编码: {driver_code}",
            summary=f"未找到司机: {driver_code}"
        )


class QueryTaskBlocksByDriver(MetaTool):
    """查询司机的所有任务块"""

    @property
    def tool_id(self) -> str:
        return "query_task_blocks_by_driver"

    @property
    def name(self) -> str:
        return "查询司机的任务块"

    @property
    def description(self) -> str:
        return "查询分配给指定司机的所有任务块信息"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.QUERY

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="driverCode",
                type="string",
                required=True,
                description="司机的英文编码",
                examples=["gaobaolin1", "zhangdongxu41"],
            )
        ]

    @property
    def returns(self) -> str:
        return "任务块列表，每个任务块包含起止站点、里程、发车时间等信息"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        driver_code = params.get("driverCode")
        if not driver_code:
            return ToolResult(success=False, error="缺少司机编码")

        blocks = context.indexer.query("task_block", "carrierDriverCode", driver_code)
        if blocks:
            block_list = [b.get("fields", {}) for b in blocks]
            return ToolResult(
                success=True,
                data=block_list,
                summary=f"找到 {len(block_list)} 个任务块",
                metadata={"entity_type": "task_block", "count": len(block_list)}
            )

        return ToolResult(
            success=False,
            error=f"司机 {driver_code} 没有分配任务块",
            summary=f"未找到任务块"
        )


class QueryTaskBlockById(MetaTool):
    """根据ID查询任务块"""

    @property
    def tool_id(self) -> str:
        return "query_task_block_by_id"

    @property
    def name(self) -> str:
        return "根据ID查询任务块"

    @property
    def description(self) -> str:
        return "根据任务块的数字ID查询任务块的详细信息"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.QUERY

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="blockId",
                type="string",
                required=True,
                description="任务块的数字ID",
                examples=["6116538", "6094728"],
            )
        ]

    @property
    def returns(self) -> str:
        return "任务块信息字典"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        block_id = params.get("blockId")
        if not block_id:
            return ToolResult(success=False, error="缺少任务块ID")

        blocks = context.indexer.query("task_block", "id", block_id)
        if blocks:
            fields = blocks[0].get("fields", {})
            return ToolResult(
                success=True,
                data=fields,
                summary=f"找到任务块: {block_id}",
                metadata={"entity_type": "task_block"}
            )

        return ToolResult(
            success=False,
            error=f"未找到任务块: {block_id}",
            summary=f"未找到任务块: {block_id}"
        )


class GetMileageRanking(MetaTool):
    """获取司机里程排名"""

    @property
    def tool_id(self) -> str:
        return "get_mileage_ranking"

    @property
    def name(self) -> str:
        return "获取里程排名"

    @property
    def description(self) -> str:
        return "获取指定司机的累积里程排名信息，排名按里程升序（第1名里程最少）"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.AGGREGATE

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="driverCode",
                type="string",
                required=True,
                description="司机的英文编码",
                examples=["gaobaolin1"],
            )
        ]

    @property
    def returns(self) -> str:
        return "排名信息，包含 rank, total_drivers, cumulative_mileage, percentile 等字段"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        driver_code = params.get("driverCode")
        if not driver_code:
            return ToolResult(success=False, error="缺少司机编码")

        # 获取所有司机里程数据
        mileage_data = context.indexer.query("driver_mileage")
        if not mileage_data:
            return ToolResult(
                success=False,
                error="没有里程数据",
                summary="没有里程数据"
            )

        # 按累积里程排序
        driver_mileages = []
        for m in mileage_data:
            fields = m.get("fields", {})
            code = fields.get("driverCode")
            mileage = fields.get("cumulativeMileage")
            if code and mileage is not None:
                driver_mileages.append({
                    "driver_code": code,
                    "cumulative_mileage": float(mileage),
                })

        # 升序排序
        driver_mileages.sort(key=lambda x: x["cumulative_mileage"])

        # 找到目标司机
        total_drivers = len(driver_mileages)
        for rank, item in enumerate(driver_mileages, 1):
            if item["driver_code"] == driver_code:
                return ToolResult(
                    success=True,
                    data={
                        "driver_code": driver_code,
                        "cumulative_mileage": item["cumulative_mileage"],
                        "rank": rank,
                        "total_drivers": total_drivers,
                        "percentile": round(rank / total_drivers * 100, 1),
                        "mileage_range": {
                            "min": driver_mileages[0]["cumulative_mileage"],
                            "max": driver_mileages[-1]["cumulative_mileage"],
                        }
                    },
                    summary=f"里程排名: 第{rank}名/共{total_drivers}名司机",
                    metadata={"entity_type": "ranking"}
                )

        return ToolResult(
            success=False,
            error=f"未找到司机 {driver_code} 的里程数据",
            summary="未找到里程数据"
        )


class GetDriverAssignment(MetaTool):
    """获取司机任务分配信息"""

    @property
    def tool_id(self) -> str:
        return "get_driver_assignment"

    @property
    def name(self) -> str:
        return "获取任务分配信息"

    @property
    def description(self) -> str:
        return "获取司机的任务分配详情，包括任务数量、本次分配里程、累积里程等"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.QUERY

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="driverCode",
                type="string",
                required=True,
                description="司机的英文编码",
                examples=["gaobaolin1"],
            )
        ]

    @property
    def returns(self) -> str:
        return "任务分配信息，包含 task_count, cumulative_mileage, assigned_mileage, work_days 等"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        driver_code = params.get("driverCode")
        if not driver_code:
            return ToolResult(success=False, error="缺少司机编码")

        assignments = context.indexer.query("driver_assignment", "driverCode", driver_code)
        if assignments:
            fields = assignments[0].get("fields", {})
            return ToolResult(
                success=True,
                data={
                    "driver_code": fields.get("driverCode"),
                    "task_count": fields.get("taskCount"),
                    "cumulative_mileage": fields.get("cumulativeMileage"),
                    "work_days": fields.get("workDays"),
                    "daily_avg_mileage": fields.get("dailyAvgMileage"),
                    "assigned_mileage": fields.get("assignedMileage"),
                },
                summary=f"任务数: {fields.get('taskCount')}, 本次分配里程: {fields.get('assignedMileage')}km",
                metadata={"entity_type": "assignment"}
            )

        return ToolResult(
            success=False,
            error=f"未找到司机 {driver_code} 的分配信息",
            summary="未找到分配信息"
        )


class GetDriverSchedule(MetaTool):
    """获取司机排班状态"""

    @property
    def tool_id(self) -> str:
        return "get_driver_schedule"

    @property
    def name(self) -> str:
        return "获取司机排班状态"

    @property
    def description(self) -> str:
        return "获取司机在指定日期的排班状态（早班/晚班/中班/休息等），包含上下班时间。支持中文姓名或英文编码查询"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.QUERY

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="driverCode",
                type="string",
                required=True,
                description="司机的中文姓名或英文编码",
                examples=["gaobaolin1", "高保林", "庞天旺", "pangtianwang"],
            ),
            ToolParameter(
                name="scheduleDate",
                type="string",
                required=False,
                description="排班日期（格式 YYYY-MM-DD），默认使用查询日期",
                examples=["2026-05-26"],
            )
        ]

    @property
    def returns(self) -> str:
        return "排班信息，包含 scheduleDate, groupName（班次名称）, groupCode, is_rest, start_time, end_time 等字段"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        driver_input = params.get("driverCode")
        schedule_date = params.get("scheduleDate") or context.date

        if not driver_input:
            return ToolResult(success=False, error="缺少司机姓名或编码")

        if not schedule_date:
            return ToolResult(success=False, error="缺少排班日期")

        # 判断是中文姓名还是英文编码
        is_name = any('一' <= c <= '鿿' for c in driver_input)
        original_input = driver_input

        # 如果是中文姓名，转换为拼音编码
        if is_name:
            driver_code = self._name_to_code(driver_input)
            if driver_code:
                logger.info(f"姓名转编码: {driver_input} -> {driver_code}")
                driver_input = driver_code
                is_name = False

        # 收集所有匹配的司机
        exact_matches = []  # 精确匹配
        prefix_matches = []  # 前缀匹配

        # 根据输入类型查询
        if is_name:
            # 中文姓名：先查询所有司机，再匹配姓名
            all_drivers = context.indexer.query("driver", schedule_date=schedule_date)
            for d in all_drivers:
                fields = d.get("fields", {})
                if fields.get("driverName") == original_input and fields.get("scheduleDate") == schedule_date:
                    exact_matches.append(d)
        else:
            # 英文编码：先尝试精确匹配，再尝试模糊匹配
            exact_matches = context.indexer.query(
                "driver",
                entity_id=driver_input,
                schedule_date=schedule_date
            )

            # 如果没有精确匹配，尝试前缀匹配（收集所有匹配）
            if not exact_matches:
                all_drivers = context.indexer.query("driver", schedule_date=schedule_date)
                for d in all_drivers:
                    fields = d.get("fields", {})
                    code = fields.get("driverCode", "")
                    # 前缀匹配
                    if code.startswith(driver_input):
                        if fields.get("scheduleDate") == schedule_date:
                            prefix_matches.append(d)
                            logger.info(f"模糊匹配: {driver_input} -> {code}")

        # 合并匹配结果
        matched_drivers = exact_matches if exact_matches else prefix_matches

        if not matched_drivers:
            input_type = "姓名" if is_name else "编码"
            return ToolResult(
                success=False,
                error=f"未找到司机({input_type}) {original_input} 在 {schedule_date} 的排班信息",
                summary="未找到排班信息"
            )

        # 构建结果数据的辅助函数
        def build_result(fields: dict) -> dict:
            group_name = fields.get("groupName", "")
            group_code = fields.get("groupCode", "")
            is_rest = group_name == "休息" or group_code is None or group_code == "null"
            work_time = self._parse_work_time(fields)

            result_data = {
                "driver_code": fields.get("driverCode"),
                "driver_name": fields.get("driverName"),
                "schedule_date": schedule_date,
                "group_name": group_name,
                "group_code": group_code,
                "is_rest": is_rest,
                "attendance_status": fields.get("attendanceStatus"),
            }
            result_data.update(work_time)
            return result_data

        # 单个匹配：返回单个结果（保持兼容）
        if len(matched_drivers) == 1:
            fields = matched_drivers[0].get("fields", {})
            result_data = build_result(fields)

            summary = f"排班: {result_data['group_name']}"
            if result_data["is_rest"]:
                summary += "（休息）"
            elif result_data.get("start_time") or result_data.get("end_time"):
                summary += f"（{result_data.get('start_time', '?')} - {result_data.get('end_time', '?')}）"

            return ToolResult(
                success=True,
                data=result_data,
                summary=summary,
                metadata={"entity_type": "schedule", "is_rest": result_data["is_rest"]}
            )

        # 多个匹配：返回所有结果列表
        logger.info(f"模糊匹配到 {len(matched_drivers)} 个司机: {original_input}")
        results = []
        for d in matched_drivers:
            fields = d.get("fields", {})
            results.append(build_result(fields))

        # 生成汇总
        summary_parts = []
        for r in results:
            if r["is_rest"]:
                summary_parts.append(f"{r['driver_name']}({r['driver_code']}): 休息")
            else:
                time_info = ""
                if r.get("start_time"):
                    time_info = f" {r['start_time']}"
                    if r.get("end_time"):
                        end = f"次日{r['end_time']}" if r.get("cross_day") else r['end_time']
                        time_info += f"-{end}"
                summary_parts.append(f"{r['driver_name']}({r['driver_code']}): {r['group_name']}{time_info}")

        return ToolResult(
            success=True,
            data={"drivers": results, "count": len(results), "is_multiple": True},
            summary=f"找到 {len(results)} 个匹配: " + "; ".join(summary_parts),
            metadata={"entity_type": "schedule", "multiple": True}
        )

    def _name_to_code(self, name: str) -> str | None:
        """将中文姓名转换为拼音编码"""
        try:
            from pypinyin import pinyin, Style
            pinyin_list = pinyin(name, style=Style.NORMAL)
            return ''.join([p[0] for p in pinyin_list])
        except ImportError:
            logger.warning("pypinyin 未安装，无法转换姓名")
            return None
        except Exception as e:
            logger.warning(f"姓名转拼音失败: {e}")
            return None

    def _parse_work_time(self, fields: dict) -> dict:
        """
        解析工作时间

        支持两种格式:
        1. 简单格式: startTime="1D04:00", endTime="1D19:30"
        2. workTime1Json: {"startTime": "04:30:00", "endTime": "18:00:00", ...}
        """
        result = {
            "start_time": None,
            "end_time": None,
            "min_start_time": None,
            "max_end_time": None,
            "cross_day": False,  # 是否跨天
        }

        # 方式1：直接字段
        start_time = fields.get("startTime")
        end_time = fields.get("endTime")

        if start_time and start_time not in ("None", "null", ""):
            result["start_time"] = self._format_time(start_time)
            result["cross_day"] = self._is_cross_day(start_time, end_time)

        if end_time and end_time not in ("None", "null", ""):
            result["end_time"] = self._format_time(end_time)

        # 方式2：workTime1Json（优先级更高）
        work_time_json = fields.get("workTime1Json")
        if work_time_json and isinstance(work_time_json, dict):
            if work_time_json.get("startTime"):
                result["start_time"] = work_time_json["startTime"][:5]  # HH:MM
            if work_time_json.get("endTime"):
                result["end_time"] = work_time_json["endTime"][:5]
            if work_time_json.get("minStartTime"):
                result["min_start_time"] = work_time_json["minStartTime"][:5]
            if work_time_json.get("maxEndTime"):
                result["max_end_time"] = work_time_json["maxEndTime"][:5]
            # 判断跨天
            if work_time_json.get("isToday") == 0:
                result["cross_day"] = True

        return result

    def _format_time(self, time_str: str) -> str:
        """
        格式化时间字符串

        输入格式: "1D04:00" 或 "2D09:10"
        输出格式: "04:00" 或 "次日09:10"
        """
        if not time_str:
            return None

        import re
        match = re.match(r'(\d+)D(\d{2}:\d{2})', time_str)
        if match:
            day = int(match.group(1))
            time_part = match.group(2)
            if day == 1:
                return time_part
            elif day == 2:
                return f"次日{time_part}"
            else:
                return f"第{day}天{time_part}"

        return time_str

    def _is_cross_day(self, start_time: str, end_time: str) -> bool:
        """判断是否跨天"""
        if not start_time or not end_time:
            return False

        import re
        start_match = re.match(r'(\d+)D', start_time)
        end_match = re.match(r'(\d+)D', end_time)

        if start_match and end_match:
            start_day = int(start_match.group(1))
            end_day = int(end_match.group(1))
            return end_day > start_day

        return False


class ExtractField(MetaTool):
    """从数据中提取字段"""

    @property
    def tool_id(self) -> str:
        return "extract_field"

    @property
    def name(self) -> str:
        return "提取字段"

    @property
    def description(self) -> str:
        return "从上一步查询结果中提取指定字段的值，支持嵌套字段路径（如 workTime1Json.startTime）"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.EXTRACT

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="fieldPath",
                type="string",
                required=True,
                description="字段路径，支持嵌套（用.分隔）",
                examples=["driverCode", "groupName", "workTime1Json.startTime"],
            ),
            ToolParameter(
                name="fromPrevious",
                type="boolean",
                required=False,
                description="是否从上一步结果提取",
                default=True,
            )
        ]

    @property
    def returns(self) -> str:
        return "字段值"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        field_path = params.get("fieldPath")
        if not field_path:
            return ToolResult(success=False, error="缺少字段路径")

        # 从上一步结果获取数据
        data = None
        if context.previous_result and context.previous_result.success:
            data = context.previous_result.data

        if not data:
            return ToolResult(
                success=False,
                error="没有可提取的数据",
                summary="没有可提取的数据"
            )

        # 提取字段值
        value = self._get_nested_value(data, field_path)

        return ToolResult(
            success=True,
            data=value,
            summary=f"{field_path} = {value}",
            metadata={"field_path": field_path}
        )

    def _get_nested_value(self, data: dict, path: str) -> Any:
        """获取嵌套字段值"""
        parts = path.split(".")
        value = data
        for part in parts:
            if isinstance(value, dict):
                value = value.get(part)
            else:
                return None
        return value


class CountRecords(MetaTool):
    """统计记录数量"""

    @property
    def tool_id(self) -> str:
        return "count_records"

    @property
    def name(self) -> str:
        return "统计记录数量"

    @property
    def description(self) -> str:
        return "统计上一步查询结果中的记录数量"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.AGGREGATE

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="fromPrevious",
                type="boolean",
                required=False,
                description="是否从上一步结果统计",
                default=True,
            )
        ]

    @property
    def returns(self) -> str:
        return "记录数量"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        data = None
        if context.previous_result and context.previous_result.success:
            data = context.previous_result.data

        if not data:
            return ToolResult(
                success=False,
                error="没有可统计的数据",
                summary="没有可统计的数据"
            )

        if isinstance(data, list):
            count = len(data)
        else:
            count = 1

        return ToolResult(
            success=True,
            data=count,
            summary=f"共 {count} 条记录",
            metadata={"count": count}
        )


class QueryTaskByProposalCode(MetaTool):
    """根据任务编码查询任务信息"""

    @property
    def tool_id(self) -> str:
        return "query_task_by_proposal_code"

    @property
    def name(self) -> str:
        return "根据任务编码查询任务"

    @property
    def description(self) -> str:
        return "根据任务编码（proposalCode，如 PB26052539552308）查询任务的详细信息"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.QUERY

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="proposalCode",
                type="string",
                required=True,
                description="任务编码（以PB开头的编码）",
                examples=["PB26052539552308", "PB26052539547278"],
            )
        ]

    @property
    def returns(self) -> str:
        return "任务信息字典，包含 transportResource.carrierDriverCode 等字段"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        proposal_code = params.get("proposalCode")
        if not proposal_code:
            return ToolResult(success=False, error="缺少任务编码")

        tasks = context.indexer.query("task", "proposalCode", proposal_code)
        if tasks:
            fields = tasks[0].get("fields", {})
            return ToolResult(
                success=True,
                data=fields,
                summary=f"找到任务: {proposal_code}",
                metadata={"entity_type": "task"}
            )

        return ToolResult(
            success=False,
            error=f"未找到任务: {proposal_code}",
            summary=f"未找到任务: {proposal_code}"
        )


class QueryTasksByDriver(MetaTool):
    """查询司机的所有任务"""

    @property
    def tool_id(self) -> str:
        return "query_tasks_by_driver"

    @property
    def name(self) -> str:
        return "查询司机的任务"

    @property
    def description(self) -> str:
        return "查询分配给指定司机的所有任务信息"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.QUERY

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="driverCode",
                type="string",
                required=True,
                description="司机的英文编码",
            )
        ]

    @property
    def returns(self) -> str:
        return "任务列表"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        driver_code = params.get("driverCode")
        if not driver_code:
            return ToolResult(success=False, error="缺少司机编码")

        tasks = context.indexer.query("task", "driverCode", driver_code)
        if tasks:
            task_list = [t.get("fields", {}) for t in tasks]
            return ToolResult(
                success=True,
                data=task_list,
                summary=f"找到 {len(task_list)} 个任务",
                metadata={"entity_type": "task", "count": len(task_list)}
            )

        return ToolResult(
            success=False,
            error=f"司机 {driver_code} 没有任务",
            summary="未找到任务"
        )


class ListAllDrivers(MetaTool):
    """列出所有司机及其排班信息"""

    @property
    def tool_id(self) -> str:
        return "list_all_drivers"

    @property
    def name(self) -> str:
        return "列出所有司机排班"

    @property
    def description(self) -> str:
        return "列出指定日期所有司机的排班信息，可按休息/在岗状态过滤"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.QUERY

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="filter",
                type="string",
                required=False,
                description="过滤条件: 'rest' 只看休息的, 'working' 只看在岗的, 不填则全部",
                examples=["rest", "working", ""],
            )
        ]

    @property
    def returns(self) -> str:
        return "司机列表，每个包含 driverCode, groupName, is_rest, start_time, end_time"

    def execute(self, params: dict, context: ToolContext) -> ToolResult:
        schedule_date = context.date
        if not schedule_date:
            return ToolResult(success=False, error="缺少日期")

        filter_type = params.get("filter", "").lower()

        # 查询所有司机
        all_drivers = context.indexer.query("driver", schedule_date=schedule_date)

        # 去重（同一司机可能有多条记录）
        seen_codes = set()
        drivers_info = []

        for d in all_drivers:
            fields = d.get("fields", {})
            code = fields.get("driverCode", "")
            if not code or code in seen_codes:
                continue
            if fields.get("scheduleDate") != schedule_date:
                continue
            seen_codes.add(code)

            group_name = fields.get("groupName", "")
            group_code = fields.get("groupCode", "")
            is_rest = group_name == "休息" or not group_code or group_code == "null"

            # 解析上下班时间
            work_time = self._parse_work_time(fields)

            driver_info = {
                "driver_code": code,
                "driver_name": fields.get("driverName"),
                "group_name": group_name,
                "is_rest": is_rest,
                "start_time": work_time.get("start_time"),
                "end_time": work_time.get("end_time"),
                "cross_day": work_time.get("cross_day", False),
            }

            # 根据过滤条件筛选
            if filter_type == "rest" and not is_rest:
                continue
            if filter_type == "working" and is_rest:
                continue

            drivers_info.append(driver_info)

        # 分类统计
        rest_count = sum(1 for d in drivers_info if d["is_rest"])
        working_count = len(drivers_info) - rest_count

        summary = f"共 {len(drivers_info)} 名司机"
        if filter_type == "rest":
            summary = f"休息司机: {rest_count} 名"
        elif filter_type == "working":
            summary = f"在岗司机: {working_count} 名"
        else:
            summary += f"（休息 {rest_count} 名，在岗 {working_count} 名）"

        return ToolResult(
            success=True,
            data={
                "drivers": drivers_info,
                "total": len(drivers_info),
                "rest_count": rest_count,
                "working_count": working_count,
                "schedule_date": schedule_date,
            },
            summary=summary,
            metadata={"entity_type": "driver_list"}
        )

    def _parse_work_time(self, fields: dict) -> dict:
        """解析工作时间"""
        result = {
            "start_time": None,
            "end_time": None,
            "cross_day": False,
        }

        # 方式1：直接字段
        start_time = fields.get("startTime")
        end_time = fields.get("endTime")

        if start_time and start_time not in ("None", "null", ""):
            result["start_time"] = self._format_time(start_time)

        if end_time and end_time not in ("None", "null", ""):
            result["end_time"] = self._format_time(end_time)

        # 方式2：workTime1Json
        work_time_json = fields.get("workTime1Json")
        if work_time_json and isinstance(work_time_json, dict):
            if work_time_json.get("startTime"):
                result["start_time"] = work_time_json["startTime"][:5]
            if work_time_json.get("endTime"):
                result["end_time"] = work_time_json["endTime"][:5]
            if work_time_json.get("isToday") == 0:
                result["cross_day"] = True

        return result

    def _format_time(self, time_str: str) -> str:
        """格式化时间字符串"""
        if not time_str:
            return None
        import re
        match = re.match(r'(\d+)D(\d{2}:\d{2})', time_str)
        if match:
            day = int(match.group(1))
            time_part = match.group(2)
            if day == 1:
                return time_part
            elif day == 2:
                return f"次日{time_part}"
        return time_str


# ============== 工具注册表 ==============

class ToolRegistry:
    """工具注册表"""

    _tools: dict[str, MetaTool] = {}

    @classmethod
    def register(cls, tool: MetaTool):
        """注册工具"""
        cls._tools[tool.tool_id] = tool

    @classmethod
    def get(cls, tool_id: str) -> MetaTool | None:
        """获取工具"""
        return cls._tools.get(tool_id)

    @classmethod
    def list_all(cls) -> list[MetaTool]:
        """列出所有工具"""
        return list(cls._tools.values())

    @classmethod
    def get_tool_list_for_llm(cls) -> list[dict]:
        """获取供 LLM 选择的工具列表"""
        return [t.to_dict() for t in cls._tools.values()]


# 注册所有内置工具
BUILTIN_TOOLS = [
    QueryDriver(),  # 整合的司机查询工具
    QueryDriverByName(),
    QueryDriverByCode(),
    QueryTaskBlocksByDriver(),
    QueryTaskBlockById(),
    QueryTaskByProposalCode(),
    QueryTasksByDriver(),
    GetMileageRanking(),
    GetDriverAssignment(),
    GetDriverSchedule(),
    ListAllDrivers(),  # 批量查询司机排班
    ExtractField(),
    CountRecords(),
]

for tool in BUILTIN_TOOLS:
    ToolRegistry.register(tool)
