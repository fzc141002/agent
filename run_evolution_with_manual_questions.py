#!/usr/bin/env python
"""
手动问题模板进化示例

演示如何使用手动指定的问题列表进行批量进化
"""
from __future__ import annotations

import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from total_qa.question_generator import GeneratedQuestion
from total_qa.question_generator.advanced_generator import generate_advanced_questions
from total_qa.batch_evolution import BatchTemplateEvolution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """主函数"""
    log_path = "total_qa/data/cde38f0978614554a9b0a266d4381643.log"

    print("=" * 60)
    print("手动问题 + 自动生成问题 批量进化")
    print("=" * 60)

    # 1. 手动指定的问题（你提供的两个问题）
    manual_questions = [
        GeneratedQuestion(
            question="为什么没有给 liguang185 安排任务？",
            category="任务分配",
            entities={"driver": "liguang185"},
            answer_hint="需要检查司机排班状态、车辆绑定、时间匹配等因素",
            priority=5,
        ),
        GeneratedQuestion(
            question="为什么给 gaobaolin1 分发了亳州利辛站的往返任务以及阜阳颍泉站的正向任务以及阜阳陋室铭驻场小站的逆向任务？",
            category="任务分配",
            entities={
                "driver": "gaobaolin1",
                "station1": "亳州利辛站",
                "station2": "阜阳颍泉站",
                "station3": "阜阳陋室铭驻场小站",
            },
            answer_hint="需要分析任务组合逻辑、时间窗口匹配、路线优化等因素",
            priority=5,
        ),
    ]

    print(f"手动问题数: {len(manual_questions)}")
    for q in manual_questions:
        print(f"  [{q.category}] {q.question}")

    # 2. 从日志自动生成更多问题
    print()
    print("从日志自动生成问题...")

    auto_questions = generate_advanced_questions(log_path)
    print(f"自动生成问题数: {len(auto_questions)}")

    # 3. 合并问题（去重）
    all_questions = list(manual_questions)
    seen_questions = {q.question for q in manual_questions}

    for q in auto_questions:
        if q.question not in seen_questions:
            all_questions.append(q)
            seen_questions.add(q.question)

    print(f"合并后总问题数: {len(all_questions)}")

    # 4. 批量进化
    print()
    print("开始批量进化...")

    manager = BatchTemplateEvolution()
    result = manager.evolve_batch(
        questions=all_questions,
        merge_similar=True,
        similarity_threshold=0.85,
    )

    # 5. 输出结果
    print()
    print("=" * 60)
    print("进化结果")
    print("=" * 60)
    print(f"运行ID: {result.run_id}")
    print(f"输入问题数: {result.statistics.get('total_questions', 0)}")
    print(f"推导步骤链数: {result.statistics.get('total_steps_chains', 0)}")
    print(f"种子模板数: {result.statistics.get('total_seed_templates', 0)}")
    print(f"合并后模板数: {result.statistics.get('merged_templates', 0)}")

    print()
    print("最终模板:")
    for t in result.final_templates[:10]:
        print(f"\n--- {t.template_name} ---")
        print(f"  描述: {t.description}")
        print(f"  target_source: {t.target_source}")
        for i, step in enumerate(t.reason_flow[:3], 1):
            print(f"    {i}. {step[:60]}{'...' if len(step) > 60 else ''}")

    return result


if __name__ == "__main__":
    main()
