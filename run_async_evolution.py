#!/usr/bin/env python
"""
异步批量模板进化示例

演示异步并行处理多个问题
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from total_qa.question_generator.advanced_generator import generate_advanced_questions
from total_qa.async_batch_evolution import AsyncBatchTemplateEvolution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def main():
    """主函数"""
    log_path = "total_qa/data/cde38f0978614554a9b0a266d4381643.log"

    if not os.path.exists(log_path):
        print(f"错误: 日志文件不存在: {log_path}")
        return

    print("=" * 60)
    print("异步批量模板进化")
    print("=" * 60)
    print(f"日志文件: {log_path}")
    print()

    # Step 1: 生成问题
    print("[Step 1] 生成问题...")
    questions = generate_advanced_questions(log_path, auto_save=False)
    print(f"生成问题数: {len(questions)}")

    # 可以选择处理全部或部分问题
    # 这里取前15个进行演示
    test_questions = questions[:15]
    print(f"本次处理问题数: {len(test_questions)}")

    for i, q in enumerate(test_questions, 1):
        print(f"  {i}. [{q.category}] {q.question[:50]}...")
    print()

    # Step 2: 异步批量进化
    print("[Step 2] 异步批量进化...")
    print("-" * 40)

    start_time = time.time()

    manager = AsyncBatchTemplateEvolution(
        max_concurrent=5,  # 最大并发数
    )

    result = await manager.evolve_batch(
        questions=test_questions,
        merge_similar=True,
        similarity_threshold=0.85,
        batch_size=5,  # 每批处理的问题数
    )

    elapsed_time = time.time() - start_time

    # Step 3: 输出结果
    print()
    print("=" * 60)
    print("进化结果")
    print("=" * 60)
    print(f"运行ID: {result.run_id}")
    print(f"耗时: {elapsed_time:.2f} 秒")
    print(f"统计信息:")
    for k, v in result.statistics.items():
        print(f"  {k}: {v}")

    print()
    print("最终模板:")
    for t in result.final_templates[:5]:
        print(f"\n--- {t.template_name} ---")
        print(f"  描述: {t.description[:60]}..." if len(t.description) > 60 else f"  描述: {t.description}")
        print(f"  target_source: {t.target_source}")
        print(f"  推理步骤:")
        for i, step in enumerate(t.reason_flow[:2], 1):
            print(f"    {i}. {step[:60]}..." if len(step) > 60 else f"    {i}. {step}")

    print()
    print(f"保存位置: total_qa/data/async_batch_evolution/{result.run_id}/")

    return result


if __name__ == "__main__":
    asyncio.run(main())
