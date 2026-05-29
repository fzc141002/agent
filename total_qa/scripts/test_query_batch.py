"""
测试脚本：批量生成问题并查询，保存结果

用法:
    python -m total_qa.scripts.test_query_batch
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from total_qa.scripts.log_query import LogQueryEngine

# 测试问题集
# 格式: (车队, 日期, 问题, 预期类型)
# 预期类型: "valid" = 有效问题, "invalid" = 问题本身有误, "edge" = 边界情况
TEST_QUESTIONS = [
    # ========== 558L558 车队 (2026-05-26) ==========
    # 有效问题 - 司机任务查询
    ("558L558", "2026-05-26", "gaobaolin1 被分配了哪些任务？", "valid"),
    ("558L558", "2026-05-26", "张东续今天有几个任务块？", "valid"),
    ("558L558", "2026-05-26", "liguiqing5 为什么被分配了这么多任务？", "valid"),
    ("558L558", "2026-05-26", "zhangchuanyin 的累积里程是多少？排名如何？", "valid"),

    # 有效问题 - 任务块详情
    ("558L558", "2026-05-26", "任务块 6116538 分配给了哪个司机？", "valid"),
    ("558L558", "2026-05-26", "任务块 6094728 从哪里到哪里？几点发车？", "valid"),

    # 有效问题 - 为什么类
    ("558L558", "2026-05-26", "为什么给 gaobaolin1 分发了亳州利辛站的往返任务？", "valid"),
    ("558L558", "2026-05-26", "为什么 liguiqing5 的累积里程最低却分配了较多任务？", "valid"),

    # 无效问题 - 司机不存在
    ("558L558", "2026-05-26", "wangxiaoming 被分配了哪些任务？", "invalid"),  # 不存在的司机
    ("558L558", "2026-05-26", "张三今天上班了吗？", "invalid"),  # 不存在的司机

    # 无效问题 - 任务块不存在
    ("558L558", "2026-05-26", "任务块 9999999 分配给了谁？", "invalid"),  # 不存在的任务块

    # 无效问题 - 事实错误
    ("558L558", "2026-05-26", "liguiqing5 被分配了亳州利辛站的任务吗？", "invalid"),  # 实际没有
    ("558L558", "2026-05-26", "zhangchuanyin 的累积里程是车队最低的吗？", "invalid"),  # 实际是最高之一

    # 边界情况
    ("558L558", "2026-05-26", "今天天气怎么样？", "edge"),  # 与日志无关
    ("558L558", "2026-05-26", "帮我查一下所有司机的任务分配情况", "edge"),  # 范围太大

    # ========== 010L052 车队 (2026-05-28) ==========
    # 有效问题
    ("010L052", "2026-05-28", "张士成今天排什么班？", "valid"),
    ("010L052", "2026-05-28", "张士成今天上班了吗？", "valid"),
    ("010L052", "2026-05-28", "张士成的司机编码是什么？", "valid"),
    ("010L052", "2026-05-28", "庞天旺几点上班？", "valid"),
    ("010L052", "2026-05-28", "张亮为什么没有任务？", "valid"),

    # 无效问题
    ("010L052", "2026-05-28", "李四今天上班了吗？", "invalid"),  # 不存在的司机
    ("010L052", "2026-05-28", "任务块 12345 分配给了谁？", "invalid"),  # 可能不存在

    # 复杂问题
    ("010L052", "2026-05-28", "今天有哪些司机是休息的？", "edge"),
    ("010L052", "2026-05-28", "哪个司机被分配的任务最多？", "edge"),
]


def run_batch_test():
    """批量执行测试"""
    results = []
    output_dir = "total_qa/data/test_results"
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"batch_test_{timestamp}.json")

    print(f"开始批量测试，共 {len(TEST_QUESTIONS)} 个问题")
    print("=" * 60)

    for i, (team, date, question, expected_type) in enumerate(TEST_QUESTIONS, 1):
        print(f"\n[{i}/{len(TEST_QUESTIONS)}] 车队: {team}, 日期: {date}")
        print(f"问题: {question}")
        print(f"预期类型: {expected_type}")
        print("-" * 40)

        result_entry = {
            "test_id": i,
            "carrier_team": team,
            "date": date,
            "question": question,
            "expected_type": expected_type,
            "timestamp": datetime.now().isoformat(),
        }

        try:
            # 创建引擎并查询
            engine = LogQueryEngine(
                team, date,
                use_llm=True,
                badcase_auto_process=True
            )
            result = engine.query(question)

            # 提取关键信息
            result_entry["status"] = "success" if not result.get("error") else "error"
            result_entry["template_used"] = result.get("template", "无")
            result_entry["template_id"] = result.get("template_id", "无")

            if result.get("error"):
                result_entry["error"] = result.get("error")
                result_entry["badcase_recorded"] = result.get("badcase_recorded", False)
                result_entry["answer"] = None
                result_entry["data"] = None
            else:
                result_entry["answer"] = result.get("answer")
                result_entry["data"] = {
                    "entities": result.get("entities", []),
                    "query_steps": result.get("query_steps", []),
                    "raw_answer": result.get("raw_answer"),
                }

            print(f"状态: {result_entry['status']}")
            print(f"模板: {result_entry['template_used']}")
            if result.get("answer"):
                # 只打印答案的前200字符
                answer_preview = result["answer"][:200] + "..." if len(result["answer"]) > 200 else result["answer"]
                print(f"答案预览: {answer_preview}")

        except Exception as e:
            result_entry["status"] = "exception"
            result_entry["error"] = str(e)
            print(f"异常: {e}")

        results.append(result_entry)

        # 每5个问题保存一次（防止中途失败丢失数据）
        if i % 5 == 0:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"\n[已保存 {i} 条结果到 {output_file}]")

    # 最终保存
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 统计
    print("\n" + "=" * 60)
    print("测试完成！统计结果：")
    print(f"  总问题数: {len(results)}")
    print(f"  成功: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"  错误: {sum(1 for r in results if r['status'] == 'error')}")
    print(f"  异常: {sum(1 for r in results if r['status'] == 'exception')}")
    print(f"\n结果已保存到: {output_file}")

    return output_file


def main():
    output_file = run_batch_test()
    print(f"\n可以查看详细结果: {output_file}")


if __name__ == "__main__":
    main()
