"""
LLM 客户端 — 封装 OpenAI API 调用，支持自定义 base_url

所有 LLM 调用统一通过此模块，方便切换模型和追踪 token 消耗。
"""
from __future__ import annotations

import json
import logging

from total_qa.config import LLMConfig

logger = logging.getLogger(__name__)


class LLMClient:
    """轻量 LLM 客户端"""

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        self._client = None
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def _get_client(self):
        """懒加载 OpenAI 客户端"""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.config.api_key,
                    base_url=self.config.base_url,
                )
            except ImportError:
                raise ImportError(
                    "需要安装 openai 包: pip install openai"
                )
        return self._client

    def chat(self, system_prompt: str, user_prompt: str, temperature: float | None = None) -> str:
        """
        单轮对话调用

        Returns:
            LLM 的文本回复
        """
        client = self._get_client()
        temp = temperature if temperature is not None else self.config.temperature

        response = client.chat.completions.create(
            model=self.config.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temp,
            max_tokens=self.config.max_tokens,
        )

        # 统计 token
        if response.usage:
            self.total_input_tokens += response.usage.prompt_tokens
            self.total_output_tokens += response.usage.completion_tokens

        content = response.choices[0].message.content or ""
        return content.strip()

    def chat_json(self, system_prompt: str, user_prompt: str, temperature: float | None = None) -> dict | list:
        """
        单轮对话调用，期望返回 JSON

        自动尝试解析 LLM 输出中的 JSON 内容。
        """
        raw = self.chat(system_prompt, user_prompt, temperature)
        return self._parse_json(raw)

    def _parse_json(self, raw: str) -> dict | list:
        """从 LLM 输出中提取 JSON"""
        # 尝试直接解析
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # 尝试从 markdown code block 中提取
        import re
        patterns = [
            r"```json\s*\n(.*?)\n```",
            r"```\s*\n(.*?)\n```",
            r"```(.*?)```",
        ]
        for pattern in patterns:
            match = re.search(pattern, raw, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1).strip())
                except json.JSONDecodeError:
                    continue

        # 尟试找第一个 { ... } 或 [ ... ]
        for start_char, end_char in [("{", "}"), ("[", "]")]:
            start = raw.find(start_char)
            end = raw.rfind(end_char)
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(raw[start:end + 1])
                except json.JSONDecodeError:
                    continue

        logger.warning(f"无法解析 JSON，返回原始文本: {raw[:200]}...")
        return {"raw_output": raw}

    def get_usage_stats(self) -> dict:
        """获取 token 使用统计"""
        return {
            "model": self.config.model_name,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
        }