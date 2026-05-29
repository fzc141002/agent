#!/usr/bin/env python
"""
批量模板进化示例脚本

演示如何从日志自动生成问题并批量进化模板
"""
from __future__ import annotations

import json
import logging
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from total_qa.question_generator import generate_questions_from_log, GeneratedQuestion
from total_qa.question_generator.advanced_generator import generate_advanced_questions
from total_qa.batch_evolution import BatchTemplateEvolution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """主函数"""
    # 日志文件路径
    log_path = "total_qa/data/cde38f0978614554a9b0a266d4381643.log"

    if not os.path.exists(log_path):
        print(f"错误: 日志文件不存在: {log_path}")
        return

    print("=" * 60)
    print("批量模板进化演示")
    print("=" * 60)
    print(f"日志文件: {log_path}")
    print()

    # Step 1: 生成问题
    print("[Step 1] 从日志生成问题...")
    print("-" * 40)

    # 使用高级生成器
    questions = generate_advanced_questions(log_path)
    print(f"生成问题数: {len(questions)}")
    print()

    print("生成的问题列表:")
    for i, q in enumerate(questions, 1):
        print(f"  {i}. [{q.category}] {q.question}")
        if q.entities:
            print(f"     实体: {json.dumps(q.entities, ensure_ascii=False)}")
    print()

    # Step 2: 批量进化
    print("[Step 2] 批量进化模板...")
    print("-" * 40)

    manager = BatchTemplateEvolution()
    result = manager.evolve_batch(
        questions=questions,
        merge_similar=True,
        similarity_threshold=0.85,
    )

    # Step 3: 输出结果
    print()
    print("=" * 60)
    print("进化结果")
    print("=" * 60)
    print(f"运行ID: {result.run_id}")
    print(f"输入问题数: {result.statistics.get('total_questions', 0)}")
    print(f"推导步骤链数: {result.statistics.get('total_steps_chains', 0)}")
    print(f"种子模板数: {result.statistics.get('total_seed_templates', 0)}")
    print(f"合并后模板数: {result.statistics.get('merged_templates', 0)}")
    print(f"合并比例: {result.statistics.get('merge_ratio', 0):.2f}x")
    print()

    print("最终模板:")
    for t in result.final_templates:
        print(f"\n--- {t.template_name} ---")
        print(f"  描述: {t.description}")
        print(f"  target_source: {t.target_source}")
        print(f"  reason_flow:")
        for i, step in enumerate(t.reason_flow, 1):
            print(f"    {i}. {step}")

    # 保存到文件
    output_dir = os.path.join(
        os.path.dirname(__file__),
        "total_qa",
        "data",
        "batch_evolution",
        result.run_id
    )
    print()
    print(f"结果已保存到: {output_dir}")


if __name__ == "__main__":
    main()
