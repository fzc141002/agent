"""
TOTAL-QA 主入口 — 快速启动示例

使用方式:
    # 设置 API Key
    export TOTAL_QA_API_KEY="your-api-key"

    # 运行完整流程 (阶段1 + 阶段2)
    python -m total_qa.main

    # 仅运行阶段1
    python -m total_qa.main --phase1-only

    # 调整参数
    python -m total_qa.main --agent-rounds 5 --max-iterations 2
"""
from __future__ import annotations

import argparse
import logging
import os

from total_qa.config import ProjectConfig
from total_qa.models.document import Document
from total_qa.models.query_trace import HumanChain, QueryTrace, TraceStep
from total_qa.indexer import DocChainExtractor
from total_qa.pipeline import TotalQAPipeline

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ── 示例数据 ──────────────────────────────────────────────────────────

def get_sample_documents() -> list[Document]:
    """创建示例文档"""
    docs = [
        Document(
            title="星巴克公司介绍",
            content=(
                "星巴克(Starbucks)是一家全球知名的咖啡连锁品牌，总部位于美国华盛顿州西雅图市。"
                "星巴克以其标志性的绿色美人鱼logo闻名，是全球最大的咖啡连锁店。"
                "星巴克由Gordon Bowker、Zev Siegl和Jerry Baldwin于1971年在西雅图创立，"
                "后来Howard Schultz加入并于1987年收购了公司，将其发展为全球品牌。"
                "截至2024年，星巴克在全球超过80个国家拥有超过38,000家门店。"
            ),
            partition_id="公司文档",
        ),
        Document(
            title="西雅图旅游景点",
            content=(
                "西雅图是华盛顿州最大的城市，也是美国太平洋西北地区的重要城市。"
                "西雅图拥有许多著名的旅游景点和地标建筑。"
                "太空针塔(Space Needle)是西雅图最具标志性的建筑，建于1962年，"
                "高184米，是西雅图世界博览会的遗产。"
                "派克市场(Pike Place Market)是西雅图著名的农贸市场，"
                "始建于1907年，以其飞鱼表演(fish-throwing)而闻名。"
                "派克市场也是星巴克第一家门店的所在地。"
                "其他著名景点包括太平洋科学中心、西雅图艺术博物馆等。"
            ),
            partition_id="城市文档",
        ),
        Document(
            title="华盛顿州地理",
            content=(
                "华盛顿州位于美国西北部，西邻太平洋，北接加拿大。"
                "华盛顿州的首府是奥林匹亚(Olympia)，最大城市是西雅图。"
                "西雅图位于普吉特海湾(Puget Sound)沿岸，是重要的港口城市。"
                "华盛顿州的经济以科技产业为主，亚马逊和微软的总部都位于此。"
                "雷尼尔山(Mount Rainier)是华盛顿州的标志性地标，海拔4392米。"
            ),
            partition_id="地理文档",
        ),
    ]
    return docs


def get_sample_human_chains() -> list[HumanChain]:
    """创建示例人工链路"""
    chains = [
        HumanChain(
            query="星巴克总部所在城市的著名市场中，哪个市场以飞鱼表演闻名？",
            steps=[
                {
                    "sub_query": "找到星巴克总部所在城市",
                    "target_source": "公司文档",
                    "output_var": "hq_city",
                },
                {
                    "sub_query": "找到该城市的著名市场",
                    "target_source": "城市文档",
                    "output_var": "famous_market",
                    "input_vars": ["hq_city"],
                },
            ],
            answer="派克市场(Pike Place Market)",
        ),
        HumanChain(
            query="华盛顿州最大城市中标志性地标建筑叫什么？",
            steps=[
                {
                    "sub_query": "找到华盛顿州最大城市",
                    "target_source": "地理文档",
                    "output_var": "largest_city",
                },
                {
                    "sub_query": "找到该城市的标志性地标建筑",
                    "target_source": "城市文档",
                    "output_var": "landmark",
                    "input_vars": ["largest_city"],
                },
            ],
            answer="太空针塔(Space Needle)",
        ),
    ]
    return chains


def get_sample_eval_traces() -> list[QueryTrace]:
    """创建示例评估轨迹"""
    traces = [
        QueryTrace(
            query="星巴克总部所在城市有哪些著名的旅游景点？",
            steps=[
                TraceStep(step=1, sub_query="星巴克总部在哪", target_source="公司文档"),
                TraceStep(step=2, sub_query="西雅图的旅游景点", target_source="城市文档"),
            ],
            final_answer="太空针塔、派克市场、太平洋科学中心、西雅图艺术博物馆",
            source="human",
        ),
        QueryTrace(
            query="华盛顿州首府是哪个城市？",
            steps=[
                TraceStep(step=1, sub_query="华盛顿州首府", target_source="地理文档"),
            ],
            final_answer="奥林匹亚(Olympia)",
            source="human",
        ),
    ]
    return traces


def build_chains_from_docs(llm, doc_dir: str | None = None) -> list[HumanChain]:
    """
    从算法设计文档自动提取查询链路

    如果 doc_dir 下有 .md 文件，则自动提取链路作为人工链路使用
    """
    if doc_dir is None:
        doc_dir = os.path.join(os.path.dirname(__file__), "data", "算法设计区")

    if not os.path.isdir(doc_dir):
        logger.info(f"算法设计文档目录不存在: {doc_dir}，跳过自动提取")
        return []

    extractor = DocChainExtractor(llm)
    chains = extractor.extract_from_directory(doc_dir)

    if chains:
        logger.info(f"从算法设计文档自动提取了 {len(chains)} 条查询链路")
    return chains


def main():
    parser = argparse.ArgumentParser(description="TOTAL-QA Pipeline")
    parser.add_argument("--phase1-only", action="store_true", help="仅运行阶段1")
    parser.add_argument("--agent-rounds", type=int, default=3, help="Agent 探索轮数")
    parser.add_argument("--max-iterations", type=int, default=2, help="模板更新迭代轮数")
    parser.add_argument("--doc-dir", type=str, default=None, help="算法设计文档目录 (自动提取链路)")
    parser.add_argument("--verbose", action="store_true", help="详细日志")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # 初始化
    config = ProjectConfig()
    pipeline = TotalQAPipeline(config)

    # 加载示例数据
    documents = get_sample_documents()
    human_chains = get_sample_human_chains()
    partition_names = ["公司文档", "城市文档", "地理文档"]

    # 从算法设计文档自动提取链路 + 扫描子目录分区
    doc_dir = args.doc_dir or os.path.join(os.path.dirname(__file__), "data")
    if os.path.isdir(doc_dir):
        # 1) 扫描目录结构 → 子目录自动成为子分区
        algo_docs, algo_partitions = DocChainExtractor.scan_directory(doc_dir)
        if algo_docs:
            documents = documents + algo_docs
            partition_names = partition_names + algo_partitions
        # 2) 自动提取查询链路
        doc_chains = build_chains_from_docs(pipeline.llm, doc_dir)
        if doc_chains:
            human_chains = human_chains + doc_chains
        logger.info(f"合并后: {len(human_chains)} 条链路, {len(documents)} 个文档, {len(partition_names)} 个分区")

    # 阶段1
    templates = pipeline.run_phase1(
        human_chains=human_chains,
        documents=documents,
        partition_names=partition_names,
        agent_rounds=args.agent_rounds,
    )

    # 打印模板
    logger.info(f"\n阶段1 产出模板 ({len(templates)} 个):")
    for t in templates:
        logger.info(f"  - {t.template_id}: {t.template_name}")

    if not args.phase1_only:
        # 阶段2
        eval_traces = get_sample_eval_traces()
        updated_templates = pipeline.run_phase2(
            templates=templates,
            eval_traces=eval_traces,
            max_iterations=args.max_iterations,
        )

        # 打印最终模板
        logger.info(f"\n最终模板 ({len(updated_templates)} 个):")
        for t in updated_templates:
            logger.info(
                f"  - {t.template_id}: {t.template_name} "
                f"(score={t.score:.3f})"
            )

    logger.info("\n全部流程完成!")


if __name__ == "__main__":
    main()