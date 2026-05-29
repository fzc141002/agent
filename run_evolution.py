"""
模板进化入口

使用方式:
    python run_evolution.py

配置文件: evolution_config.json
"""
import json
import logging
import os
import sys

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from total_qa.template_evolution import TemplateEvolutionManager
from total_qa.models.document import Document
from total_qa.log_processor.indexer import LogIndexer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── 配置文件路径 ────────────────────────────────────────────────────────

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "evolution_config.json")


def load_config():
    """加载配置文件"""
    if not os.path.exists(CONFIG_FILE):
        # 创建默认配置
        default_config = {
            "question": "为什么没有给 liguang185 安排任务",
            "answer": "该司机在司机排班中是休息",
            "log_file": "/Users/fanzhuocheng.1/Downloads/cde38f0978614554a9b0a266d4381643.log",
            "partition_name": "driver_schedule",
            "max_iterations": 2,
        }
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(default_config, f, ensure_ascii=False, indent=2)
        print(f"已创建默认配置文件: {CONFIG_FILE}")
        print("请修改配置文件后重新运行")
        return None

    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    """主入口"""
    print("=" * 60)
    print("模板进化")
    print("=" * 60)

    # 加载配置
    config = load_config()
    if not config:
        return

    question = config.get("question", "")
    answer = config.get("answer", "")
    log_file = config.get("log_file", "")
    partition_name = config.get("partition_name", "default")
    max_iterations = config.get("max_iterations", 2)

    print(f"\n问题: {question}")
    print(f"答案: {answer}")
    print(f"日志文件: {log_file}")
    print(f"分区: {partition_name}")
    print(f"迭代次数: {max_iterations}")

    # 准备文档
    documents = None
    if log_file and os.path.exists(log_file):
        print(f"\n加载日志文件...")
        indexer = LogIndexer()
        indexer.build_index(log_file)

        # 转换为 Document 格式 - 每个实体一个独立文档
        stats = indexer.get_stats()
        print(f"  解析出 {stats}")

        # 根据分区名选择数据源
        source_mapping = {
            "driver_schedule": ["driver", "work_group"],
            "task_assignment": ["task", "resource"],
            "vehicle_resource": ["resource", "node"],
            "default": None,
        }

        entity_types = source_mapping.get(partition_name)
        if entity_types is None:
            entity_types = list(indexer._indexes.keys())

        # 每个实体创建一个独立的文档，避免分块拆散实体信息
        documents = []
        for entity_type in entity_types:
            if entity_type not in indexer._indexes:
                continue
            index = indexer._indexes[entity_type]
            for entity in index.entities:
                content = f"[{entity_type}] {entity.get('entity_id')}\n"
                for k, v in entity.get('fields', {}).items():
                    content += f"  {k}: {v}\n"
                doc = Document(
                    title=f"{entity_type}: {entity.get('entity_id')}",
                    content=content,
                )
                documents.append(doc)
            print(f"  {entity_type}: {len(index.entities)} 条记录")

    # 执行进化
    print("\n" + "-" * 60)
    print("开始进化...")
    print("-" * 60)

    manager = TemplateEvolutionManager()
    run = manager.evolve(
        question=question,
        answer=answer,
        documents=documents,
        partition_name=partition_name,
        max_iterations=max_iterations,
    )

    # 输出结果
    print("\n" + "=" * 60)
    print("进化完成")
    print("=" * 60)
    print(f"运行ID: {run.run_id}")
    print(f"最终模板数: {len(run.final_templates)}")

    for t in run.final_templates:
        print(f"\n【{t.template_name}】")
        print(f"  target_source: {t.target_source}")
        for i, step in enumerate(t.reason_flow, 1):
            print(f"  {i}. {step[:50]}{'...' if len(step) > 50 else ''}")

    print(f"\n详细结果保存在: data/evolution/{run.run_dir}/")


if __name__ == "__main__":
    main()
