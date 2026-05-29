"""
模板进化命令行工具

使用方式:
    # 执行模板进化
    python -m total_qa.evolve_cli --question "为什么没有给 liguang185 安排任务" --answer "该司机在司机排班中是休息"

    # 指定日志文件
    python -m total_qa.evolve_cli --question "..." --answer "..." --log /path/to/log.log

    # 从日志批量生成问题并进化
    python -m total_qa.evolve_cli --batch-evolve --log /path/to/log.log

    # 查看所有进化运行
    python -m total_qa.evolve_cli --list

    # 查看某次进化详情
    python -m total_qa.evolve_cli --show 20260527_184813_为什么没有给liguang185安排

    # 指定迭代次数
    python -m total_qa.evolve_cli --question "..." --answer "..." --iterations 3

    # 合并相似模板
    python -m total_qa.evolve_cli --merge-templates --input templates.json --output merged.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from total_qa.config import ProjectConfig
from total_qa.llm_client import LLMClient
from total_qa.models.document import Document
from total_qa.log_processor.indexer import LogIndexer
from total_qa.template_evolution import TemplateEvolutionManager
from total_qa.batch_evolution import BatchTemplateEvolution
from total_qa.question_generator import generate_questions_from_log, GeneratedQuestion
from total_qa.question_generator.advanced_generator import generate_advanced_questions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def cmd_evolve(args):
    """执行模板进化"""
    print("=" * 60)
    print("模板进化")
    print("=" * 60)
    print(f"问题: {args.question}")
    print(f"答案: {args.answer}")

    # 准备文档
    documents = None
    if args.log:
        print(f"\n加载日志文件: {args.log}")
        # 解析日志文件
        indexer = LogIndexer()
        indexer.build_index(args.log)

        # 转换为 Document 格式
        docs_content = []
        for entity_type, entities in indexer._indexes.items():
            for entity in entities.entities:
                content = f"{entity_type}: {entity.get('entity_id')}\n"
                for k, v in entity.get('fields', {}).items():
                    content += f"  - {k}: {v}\n"
                docs_content.append(content)

        if docs_content:
            documents = [Document(
                title=f"日志数据 ({os.path.basename(args.log)})",
                content="\n".join(docs_content),
            )]
            print(f"  解析出 {len(docs_content)} 个实体")

    if not documents:
        # 使用默认的空文档
        print("\n未指定日志文件，将使用模拟文档")

    # 执行进化
    print(f"\n开始进化 (最大迭代次数: {args.iterations})...")
    print("-" * 60)

    manager = TemplateEvolutionManager()
    run = manager.evolve(
        question=args.question,
        answer=args.answer,
        documents=documents,
        partition_name=args.partition,
        max_iterations=args.iterations,
    )

    # 输出结果
    print("\n" + "=" * 60)
    print("进化结果")
    print("=" * 60)
    print(f"运行ID: {run.run_id}")
    print(f"步骤链数: {len(run.steps_chain)}")
    print(f"种子模板数: {len(run.seed_templates)}")
    print(f"迭代次数: {len(run.iterations)}")
    print(f"最终模板数: {len(run.final_templates)}")

    print("\n最终模板:")
    for t in run.final_templates:
        print(f"\n--- {t.template_name} ---")
        print(f"  target_source: {t.target_source}")
        print(f"  reason_flow:")
        for i, step in enumerate(t.reason_flow, 1):
            print(f"    {i}. {step[:60]}{'...' if len(step) > 60 else ''}")

    print(f"\n保存位置: data/evolution/{run.run_dir}/")

    return run


def cmd_list(args):
    """列出所有进化运行"""
    manager = TemplateEvolutionManager()
    runs = manager.list_runs()

    print("=" * 60)
    print(f"所有进化运行 ({len(runs)} 个)")
    print("=" * 60)

    if not runs:
        print("  (无)")
        return

    for run_id in runs:
        # 加载基本信息
        try:
            data = manager.load_run(run_id)
            question = data.get('input', {}).get('question', '?')[:40]
            print(f"\n{run_id}")
            print(f"  问题: {question}...")
        except Exception as e:
            print(f"\n{run_id}")
            print(f"  (加载失败: {e})")

    return runs


def cmd_show(args):
    """显示某次进化详情"""
    manager = TemplateEvolutionManager()

    try:
        data = manager.load_run(args.run_id)
    except ValueError as e:
        print(f"错误: {e}")
        return None

    print("=" * 60)
    print(f"进化详情: {args.run_id}")
    print("=" * 60)

    # 输入
    input_data = data.get('input', {})
    print("\n【输入】")
    print(f"  问题: {input_data.get('question', '?')}")
    print(f"  答案: {input_data.get('answer', '?')}")
    print(f"  时间: {input_data.get('created_at', '?')}")

    # 步骤链
    steps_chain = data.get('steps_chain', {})
    print("\n【步骤链】")
    for i, step in enumerate(steps_chain.get('steps', []), 1):
        print(f"  {i}. {step.get('sub_query', '?')}")
        print(f"     target: {step.get('target_source', '?')}")

    # 种子模板
    seed_templates = data.get('seed_templates', [])
    print("\n【种子模板】")
    for t in seed_templates:
        print(f"  - {t.get('template_name', '?')}")

    # 迭代过程
    iterations = data.get('iterations', [])
    print("\n【迭代过程】")
    for iteration in iterations:
        print(f"\n  {iteration.get('iteration', '?')}:")
        for t in iteration.get('eval_result', []):
            print(f"    - {t.get('template_name')}: score={t.get('score', 0):.2f}")
        for f in iteration.get('feedback', []):
            print(f"    → {f.get('decision')}: {f.get('feedback', '')[:50]}...")

    # 最终模板
    final_templates = data.get('final_template', [])
    print("\n【最终模板】")
    for t in final_templates:
        print(f"\n  --- {t.get('template_name', '?')} ---")
        print(f"  target_source: {t.get('target_source', '?')}")
        print(f"  reason_flow:")
        for i, step in enumerate(t.get('reason_flow', []), 1):
            print(f"    {i}. {step[:60]}{'...' if len(step) > 60 else ''}")

        example = t.get('example', {})
        if example:
            print(f"  示例问题: {example.get('example_problem', '?')[:40]}...")
            print(f"  示例答案: {example.get('final_answer', '?')[:40]}...")

    return data


def cmd_export(args):
    """导出最终模板到模板池"""
    manager = TemplateEvolutionManager()

    try:
        data = manager.load_run(args.run_id)
    except ValueError as e:
        print(f"错误: {e}")
        return None

    final_templates = data.get('final_template', [])
    if not final_templates:
        print("没有最终模板可导出")
        return None

    # 导出到模板池
    config = ProjectConfig()
    output_path = os.path.join(config.template_dir, f"evolved_{args.run_id}.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_templates, f, ensure_ascii=False, indent=2)

    print(f"已导出 {len(final_templates)} 个模板到: {output_path}")
    return output_path


def cmd_batch_evolve(args):
    """批量进化：从日志生成问题并批量进化模板"""
    print("=" * 60)
    print("批量模板进化")
    print("=" * 60)

    if not args.log:
        print("错误: 批量进化需要指定 --log 参数")
        return None

    print(f"日志文件: {args.log}")

    # 1. 从日志生成问题
    print("\n[Step 1] 从日志生成问题...")
    if args.advanced:
        questions = generate_advanced_questions(args.log)
    else:
        questions = generate_questions_from_log(args.log)

    if not questions:
        print("未能从日志中生成问题")
        return None

    print(f"生成问题数: {len(questions)}")

    # 显示问题列表
    print("\n生成的问题:")
    for i, q in enumerate(questions[:10], 1):
        print(f"  {i}. [{q.category}] {q.question}")
    if len(questions) > 10:
        print(f"  ... 还有 {len(questions) - 10} 个问题")

    # 保存问题
    questions_path = os.path.join(
        os.path.dirname(__file__),
        "data",
        "batch_evolution",
        f"questions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    os.makedirs(os.path.dirname(questions_path), exist_ok=True)
    with open(questions_path, 'w', encoding='utf-8') as f:
        json.dump([q.to_dict() for q in questions], f, ensure_ascii=False, indent=2)
    print(f"问题已保存到: {questions_path}")

    # 2. 批量进化
    print("\n[Step 2] 批量进化模板...")
    manager = BatchTemplateEvolution()

    result = manager.evolve_batch(
        questions=questions,
        partition_name=args.partition,
        merge_similar=not args.no_merge,
        similarity_threshold=args.similarity_threshold,
    )

    # 3. 输出结果
    print("\n" + "=" * 60)
    print("批量进化结果")
    print("=" * 60)
    print(f"运行ID: {result.run_id}")
    print(f"输入问题数: {result.statistics.get('total_questions', 0)}")
    print(f"步骤链数: {result.statistics.get('total_steps_chains', 0)}")
    print(f"种子模板数: {result.statistics.get('total_seed_templates', 0)}")
    print(f"合并后模板数: {result.statistics.get('merged_templates', 0)}")
    print(f"合并比例: {result.statistics.get('merge_ratio', 0):.2f}x")

    print("\n最终模板:")
    for t in result.final_templates[:10]:
        print(f"\n--- {t.template_name} ---")
        print(f"  target_source: {t.target_source}")
        print(f"  reason_flow:")
        for i, step in enumerate(t.reason_flow[:3], 1):
            print(f"    {i}. {step[:60]}{'...' if len(step) > 60 else ''}")

    print(f"\n保存位置: data/batch_evolution/{result.run_id}/")

    return result


def cmd_merge_templates(args):
    """合并相似模板"""
    print("=" * 60)
    print("模板合并")
    print("=" * 60)

    # 加载模板
    with open(args.input, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 转换为 ThoughtTemplate
    from total_qa.models.template import ThoughtTemplate
    templates = [ThoughtTemplate.from_dict(t) if isinstance(t, dict) else t for t in data]
    print(f"加载模板数: {len(templates)}")

    # 合并
    manager = BatchTemplateEvolution()
    merged = manager._merge_similar_templates(templates, similarity_threshold=args.similarity_threshold)

    print(f"合并后模板数: {len(merged)}")

    # 保存
    output_path = args.output or args.input.replace('.json', '_merged.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump([t.to_dict() for t in merged], f, ensure_ascii=False, indent=2)

    print(f"已保存到: {output_path}")
    return merged


from datetime import datetime


def main():
    parser = argparse.ArgumentParser(
        description="模板进化命令行工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 执行模板进化
  python -m total_qa.evolve_cli -q "为什么没有给 liguang185 安排任务" -a "该司机在司机排班中是休息"

  # 使用日志文件
  python -m total_qa.evolve_cli -q "..." -a "..." --log /path/to/log.log

  # 从日志批量生成问题并进化 (推荐)
  python -m total_qa.evolve_cli --batch-evolve --log /path/to/log.log

  # 使用高级问题生成器
  python -m total_qa.evolve_cli --batch-evolve --advanced --log /path/to/log.log

  # 查看所有运行
  python -m total_qa.evolve_cli --list

  # 查看详情
  python -m total_qa.evolve_cli --show 20260527_184813_xxx

  # 导出模板
  python -m total_qa.evolve_cli --export 20260527_184813_xxx

  # 合并相似模板
  python -m total_qa.evolve_cli --merge-templates --input templates.json --output merged.json
        """,
    )

    # 主要操作 (互斥)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "-q", "--question",
        help="问题 (执行进化)",
    )
    action.add_argument(
        "--batch-evolve",
        action="store_true",
        help="从日志批量生成问题并进化模板",
    )
    action.add_argument(
        "--merge-templates",
        action="store_true",
        help="合并相似模板",
    )
    action.add_argument(
        "--list",
        action="store_true",
        help="列出所有进化运行",
    )
    action.add_argument(
        "--show",
        metavar="RUN_ID",
        help="显示某次进化详情",
    )
    action.add_argument(
        "--export",
        metavar="RUN_ID",
        help="导出最终模板到模板池",
    )

    # 进化参数
    parser.add_argument(
        "-a", "--answer",
        help="答案 (与 --question 配合使用)",
    )
    parser.add_argument(
        "--log",
        help="日志文件路径 (可选)",
    )
    parser.add_argument(
        "--partition",
        default="default",
        help="分区名称 (默认: default)",
    )
    parser.add_argument(
        "-i", "--iterations",
        type=int,
        default=2,
        help="最大迭代次数 (默认: 2)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="详细输出",
    )

    # 批量进化参数
    parser.add_argument(
        "--advanced",
        action="store_true",
        help="使用高级问题生成器",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="不合并相似模板",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.85,
        help="模板合并相似度阈值 (默认: 0.85)",
    )

    # 模板合并参数
    parser.add_argument(
        "--input",
        help="输入模板文件 (用于 --merge-templates)",
    )
    parser.add_argument(
        "--output",
        help="输出文件 (用于 --merge-templates)",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # 执行对应命令
    if args.question:
        if not args.answer:
            parser.error("--answer 是必需的")
        cmd_evolve(args)
    elif args.batch_evolve:
        cmd_batch_evolve(args)
    elif args.merge_templates:
        if not args.input:
            parser.error("--input 是必需的")
        cmd_merge_templates(args)
    elif args.list:
        cmd_list(args)
    elif args.show:
        cmd_show(args)
    elif args.export:
        cmd_export(args)


if __name__ == "__main__":
    main()
