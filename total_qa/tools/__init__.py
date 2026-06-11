"""
原子工具模块

提供独立的、可组合的数据查询和操作工具。

架构设计:
1. MetaTool: 原子工具基类，每个工具是一个独立的数据操作单元
2. ToolRegistry: 工具注册表，管理所有可用工具
3. ToolExecutor: 工具执行器，执行工具调用和处理工具链
4. ThoughtTemplate: 思维模板，引用工具组成推理模式
"""
from total_qa.tools.meta_tools import (
    MetaTool,
    ToolCategory,
    ToolParameter,
    ToolResult,
    ToolContext,
    ToolRegistry,
    # 具体工具
    QueryDriverByName,
    QueryDriverByCode,
    QueryTaskBlocksByDriver,
    QueryTaskBlockById,
    QueryTasksByDriver,
    GetMileageRanking,
    GetDriverAssignment,
    ExtractField,
    CountRecords,
)
from total_qa.tools.executor import ToolExecutor

__all__ = [
    # 基类
    "MetaTool",
    "ToolCategory",
    "ToolParameter",
    "ToolResult",
    "ToolContext",
    "ToolRegistry",
    "ToolExecutor",
    # 查询类工具
    "QueryDriverByName",
    "QueryDriverByCode",
    "QueryTaskBlocksByDriver",
    "QueryTaskBlockById",
    "QueryTasksByDriver",
    # 聚合类工具
    "GetMileageRanking",
    "GetDriverAssignment",
    # 提取类工具
    "ExtractField",
    "CountRecords",
]
