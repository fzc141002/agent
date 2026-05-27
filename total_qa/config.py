"""
全局配置：LLM 客户端、检索参数、模板更新参数等
"""
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

# 加载 .env 文件（从项目根目录）
load_dotenv()


@dataclass
class LLMConfig:
    """LLM 调用配置"""
    model_name: str = os.getenv("TOTAL_QA_MODEL", "gpt-4.1")
    base_url: str = os.getenv("TOTAL_QA_BASE_URL", "https://api.openai.com/v1")
    api_key: str = os.getenv("TOTAL_QA_API_KEY", "sk-placeholder")
    temperature: float = 0.3
    max_tokens: int = 4096


@dataclass
class IndexerConfig:
    """文本分区索引配置"""
    # 分块参数
    chunk_size: int = 512
    chunk_overlap: int = 64
    # 检索参数
    top_k: int = 5
    # 向量检索模型（本地 sentence-transformers）
    embedding_model: str = os.getenv(
        "TOTAL_QA_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )


@dataclass
class TemplateConfig:
    """模板构建与更新配置"""
    # 模板构建
    max_sub_templates_per_chain: int = 5
    # 模板去重
    dedup_similarity_threshold: float = 0.85
    # 模板评分
    score_threshold: float = 0.5  # F(t_i) < τ 则标记为低效
    # 模板更新
    max_update_iterations: int = 3
    # 每轮评估的采样量
    eval_sample_size: int = 20


@dataclass
class AgentExplorerConfig:
    """Agent 自动探索配置"""
    max_exploration_rounds: int = 50
    entity_extraction_model: str = ""  # 默认复用 LLMConfig.model_name
    max_tries_per_step: int = 3  # 单步检索最大重试次数


@dataclass
class ProjectConfig:
    """项目总配置"""
    llm: LLMConfig = field(default_factory=LLMConfig)
    indexer: IndexerConfig = field(default_factory=IndexerConfig)
    template: TemplateConfig = field(default_factory=TemplateConfig)
    agent: AgentExplorerConfig = field(default_factory=AgentExplorerConfig)

    # 数据目录
    data_dir: str = os.path.join(os.path.dirname(__file__), "data")
    template_dir: str = os.path.join(os.path.dirname(__file__), "data", "templates")