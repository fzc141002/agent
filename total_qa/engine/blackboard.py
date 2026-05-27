"""
上下文黑板 (Context Blackboard)

多步推理中的中间变量传递机制:
- 维护一个 key→value 的黑板
- 支持多步传递、多分支依赖、回溯
"""
from __future__ import annotations

import copy
import logging

logger = logging.getLogger(__name__)


class ContextBlackboard:
    """
    上下文黑板 — 多步推理的中间变量存储

    核心功能:
    - put(key, value): 写入变量
    - get(key): 读取变量
    - resolve(template_str): 将模板字符串中的 {var} 替换为黑板中的值
    - snapshot(): 保存当前黑板状态
    - rollback(): 回退到上一个状态
    """

    def __init__(self):
        self._data: dict[str, str] = {}
        self._history: list[dict[str, str]] = []

    def put(self, key: str, value: str) -> None:
        """写入变量"""
        self._data[key] = value
        logger.debug(f"黑板写入: {key} = {value[:50]}")

    def get(self, key: str, default: str = "") -> str:
        """读取变量"""
        return self._data.get(key, default)

    def has(self, key: str) -> bool:
        """检查变量是否存在"""
        return key in self._data

    def resolve(self, template_str: str) -> str:
        """
        将模板字符串中的 {var_name} 替换为黑板中的值

        例: "华东区{category}的退货率" → "华东区电子产品的退货率"
        """
        result = template_str
        for key, value in self._data.items():
            result = result.replace(f"{{{key}}}", value)
        return result

    def snapshot(self) -> None:
        """保存当前黑板状态的快照"""
        self._history.append(copy.deepcopy(self._data))
        logger.debug(f"黑板快照已保存 (当前变量数: {len(self._data)})")

    def rollback(self) -> None:
        """回退到上一个快照状态"""
        if self._history:
            self._data = self._history.pop()
            logger.debug(f"黑板已回退 (当前变量数: {len(self._data)})")
        else:
            logger.warning("黑板无快照可回退")

    def clear(self) -> None:
        """清空黑板"""
        self._data.clear()
        self._history.clear()

    def to_dict(self) -> dict[str, str]:
        """导出黑板内容"""
        return dict(self._data)

    def all_keys(self) -> list[str]:
        """获取所有变量名"""
        return list(self._data.keys())

    def __repr__(self) -> str:
        return f"ContextBlackboard(vars={len(self._data)}, snapshots={len(self._history)})"