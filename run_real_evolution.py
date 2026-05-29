#!/usr/bin/env python
"""
真实数据驱动的模板进化

核心改进：
1. 所有实体来自真实日志
2. 每个模板都在日志上实际搜索验证
3. 命中率反映真实效果
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from total_qa.question_generator.advanced_generator import generate_advanced_questions
from total_qa.real_evolution import RealDataEvolution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """主函数"""
    log_path = "total_qa/data/cde38f0978614554a9b0a266d4381643.log"

    if not os.path.exists(log_path):
        print(f"错误: 日志文件不存在: {log_path}")
        return

    print("=" * 60)
    print("真实数据驱动的模板进化")
    print("=" * 60)
    print(f"日志文件: {log_path}")
    print()

    # Step 1: 生成问题
    print("[Step 1] 生成问题（不自动保存）...")
    questions = generate_advanced_questions(log_path, auto_save=False)
    print(f"生成问题数: {len(questions)}")

    # 只取前 10 个问题进行测试
    test_questions = questions[:10]
    print(f"本次处理问题数: {len(test_questions)}")

    for i, q in enumerate(test_questions, 1):
        print(f"  {i}. [{q.category}] {q.question}")
    print()

    # Step 2: 真实数据进化
    print("[Step 2] 真实数据驱动的模板进化...")
    print("-" * 40)
    print("核心改进:")
    print("  1. 从日志提取真实实体")
    print("  2. 基于真实数据推导步骤链")
    print("  3. 模板示例使用真实实体")
    print("  4. 在日志上实际搜索验证命中率")
    print()

    start_time = time.time()

    manager = RealDataEvolution()
    result = manager.evolve(
        questions=test_questions,
        log_path=log_path,
        max_iterations=2,
    )

    elapsed_time = time.time() - start_time

    # Step 3: 输出结果
    print()
    print("=" * 60)
    print("进化结果")
    print("=" * 60)
    print(f"运行ID: {result.run_id}")
    print(f"耗时: {elapsed_time:.2f} 秒")
    print()

    print("统计信息:")
    for k, v in result.statistics.items():
        print(f"  {k}: {v}")
    print()

    print("验证详情（前5个模板）:")
    for detail in result.validation_details[:5]:
        print(f"\n  模板: {detail['template_name']}")
        print(f"  target_source: {detail['target_source']}")
        print(f"  总命中: {detail['total_hits']}")
        print(f"  是否命中: {'✅' if detail['has_hits'] else '❌'}")
        if detail['searches']:
            print(f"  搜索记录:")
            for s in detail['searches'][:3]:
                print(f"    - '{s['query']}': {s['hits']} 条")

    print()
    print("最终模板:")
    for t in result.final_templates[:5]:
        hit_status = f"✅ 命中 {t.hit_count} 次" if t.hit_count > 0 else "❌ 未命中"
        print(f"\n--- {t.template_name} [{hit_status}] ---")
        print(f"  描述: {t.description[:50]}..." if len(t.description) > 50 else f"  描述: {t.description}")
        print(f"  target_source: {t.target_source}")
        if t.example:
            example_problem = t.example.get("example_problem", "")
            if example_problem:
                print(f"  示例问题: {example_problem[:60]}...")

    print()
    print(f"保存位置: total_qa/data/real_evolution/{result.run_id}/")

    return result


if __name__ == "__main__":
    main()
