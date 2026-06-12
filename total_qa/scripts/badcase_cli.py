"""
Badcase 交互式处理入口

提供交互式界面处理 pending 的 badcase，支持：
1. 查看问题详情
2. 手动输入正确答案
3. 触发模板进化

用法:
    # 交互式处理所有 pending
    python -m total_qa.scripts.badcase_cli

    # 处理单个 badcase
    python -m total_qa.scripts.badcase_cli --id BC_20260529_001
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime

from total_qa.scripts.badcase_handler import (
    BadcaseRecorder,
    BadcaseRecord,
    PENDING_DIR,
)
from total_qa.template_evolution import evolve_template_from_badcase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def display_badcase(badcase: BadcaseRecord) -> None:
    """显示 badcase 详情"""
    print("\n" + "=" * 60)
    print(f"Badcase ID: {badcase.badcase_id}")
    print(f"状态: {badcase.status}")
    print(f"创建时间: {badcase.created_at}")
    print("-" * 60)
    print(f"车队: {badcase.carrier_team}")
    print(f"日期: {badcase.date}")
    print(f"问题: {badcase.question}")
    print(f"错误: {badcase.error}")
    if badcase.fail_reason:
        print(f"失败原因: {badcase.fail_reason}")
    if badcase.skip_reason:
        print(f"跳过原因: {badcase.skip_reason}")
    print("=" * 60)


def get_user_input(prompt: str, default: str = "") -> str:
    """获取用户输入，支持默认值"""
    if default:
        result = input(f"{prompt} [{default}]: ").strip()
        return result if result else default
    else:
        return input(f"{prompt}: ").strip()


def process_badcase_interactive(badcase: BadcaseRecord, recorder: BadcaseRecorder) -> bool:
    """
    交互式处理单个 badcase

    Returns:
        是否成功处理
    """
    display_badcase(badcase)

    print("\n处理选项:")
    print("  1. 输入正确答案并进化模板")
    print("  2. 标记为跳过（问题与日志无关）")
    print("  3. 标记为失败（暂时无法处理）")
    print("  4. 跳过此条，处理下一条")
    print("  q. 退出")

    choice = get_user_input("\n请选择", "4")

    if choice == "q":
        print("退出。")
        sys.exit(0)

    elif choice == "1":
        # 输入正确答案
        print(f"\n问题: {badcase.question}")
        print("请输入正确答案（输入完成后按回车，支持多行，单独输入 END 结束）:")

        lines = []
        while True:
            line = input()
            if line.strip() == "END":
                break
            lines.append(line)

        correct_answer = "\n".join(lines).strip()
        if not correct_answer:
            correct_answer = input("或直接输入单行答案: ").strip()

        if not correct_answer:
            print("未输入答案，跳过处理。")
            return False

        print(f"\n正确答案: {correct_answer}")

        # 可选：输入使用的模板ID
        template_id = get_user_input("使用的模板ID（可选，留空则自动生成新模板）", "")

        # 确认处理
        confirm = get_user_input("确认执行模板进化？(y/n)", "y")
        if confirm.lower() != "y":
            print("已取消。")
            return False

        # 执行进化
        print("\n正在执行模板进化...")
        try:
            if template_id:
                # 修改现有模板
                result = evolve_template_from_badcase(
                    question=badcase.question,
                    wrong_answer=badcase.error,
                    correct_answer=correct_answer,
                    template_id=template_id,
                    carrier_team=badcase.carrier_team,
                    date=badcase.date,
                    apply=True,
                )
            else:
                # 生成新模板（使用 badcase_handler 的逻辑）
                from total_qa.scripts.badcase_handler import BadcaseProcessor
                processor = BadcaseProcessor()
                # 传入正确答案用于验证
                result = processor.process(badcase, correct_answer=correct_answer)

                if result.status == "resolved":
                    print(f"\n✅ 处理成功！")
                    print(f"   生成模板: {result.extracted_template_id}")
                    print(f"   答案: {result.resolved_answer}")
                    return True
                else:
                    print(f"\n❌ 处理失败: {result.fail_reason or result.skip_reason}")
                    return False

            if result.success:
                print(f"\n✅ 模板进化成功！")
                print(f"   模板ID: {result.failed_case.template_id if hasattr(result.failed_case, 'template_id') else 'N/A'}")
                print(f"   决策: {result.decision}")
                print(f"   操作数: {len(result.operations)}")

                # 更新 badcase 状态
                badcase.status = "resolved"
                badcase.resolved_answer = correct_answer
                badcase.processed_at = datetime.now().isoformat()
                if template_id:
                    badcase.extracted_template_id = template_id
                recorder.update_badcase(badcase)
                return True
            else:
                print(f"\n❌ 模板进化失败: {result.message}")

                # 更新 badcase 状态
                badcase.status = "failed"
                badcase.fail_reason = result.message
                badcase.processed_at = datetime.now().isoformat()
                recorder.update_badcase(badcase)
                return False

        except Exception as e:
            logger.error(f"进化失败: {e}")
            print(f"\n❌ 进化失败: {e}")
            return False

    elif choice == "2":
        # 标记为跳过
        skip_reason = get_user_input("跳过原因", "问题与日志数据无关")
        badcase.status = "skipped"
        badcase.skip_reason = skip_reason
        badcase.processed_at = datetime.now().isoformat()
        recorder.update_badcase(badcase)
        print("已标记为跳过。")
        return True

    elif choice == "3":
        # 标记为失败
        fail_reason = get_user_input("失败原因", "暂时无法处理")
        badcase.status = "failed"
        badcase.fail_reason = fail_reason
        badcase.processed_at = datetime.now().isoformat()
        recorder.update_badcase(badcase)
        print("已标记为失败。")
        return True

    else:
        print("跳过此条。")
        return False


def main():
    parser = argparse.ArgumentParser(description="Badcase 交互式处理")
    parser.add_argument(
        "--id", type=str, default=None,
        help="处理指定 ID 的 badcase"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="处理所有 pending 的 badcase"
    )
    parser.add_argument(
        "--status", action="store_true",
        help="查看 badcase 状态"
    )
    args = parser.parse_args()

    recorder = BadcaseRecorder()

    if args.status:
        # 显示状态
        badcases = recorder.get_pending_badcases()
        summary = recorder._load_summary()

        print("\n=== Badcase 状态 ===")
        print(f"总数: {summary.get('total_count', 0)}")
        print(f"待处理: {summary.get('pending_count', 0)}")
        print(f"已解决: {summary.get('resolved_count', 0)}")
        print(f"已跳过: {summary.get('skipped_count', 0)}")
        print(f"已失败: {summary.get('failed_count', 0)}")

        if badcases:
            print(f"\n待处理的问题 ({len(badcases)} 个):")
            for bc in badcases:
                print(f"  - [{bc.badcase_id}] {bc.question}")
        return

    if args.id:
        # 处理单个 badcase
        filepath = os.path.join(PENDING_DIR, f"{args.id}.json")
        if not os.path.exists(filepath):
            print(f"未找到 badcase: {args.id}")
            return

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            badcase = BadcaseRecord.from_dict(data)

        process_badcase_interactive(badcase, recorder)

    elif args.all:
        # 处理所有 pending
        badcases = recorder.get_pending_badcases()
        if not badcases:
            print("没有待处理的 badcase。")
            return

        print(f"共有 {len(badcases)} 个待处理的 badcase\n")

        processed = 0
        for badcase in badcases:
            if badcase.status == "pending":
                if process_badcase_interactive(badcase, recorder):
                    processed += 1

        print(f"\n处理完成，共处理 {processed} 个。")

    else:
        # 默认：交互式处理
        badcases = recorder.get_pending_badcases()
        if not badcases:
            print("没有待处理的 badcase。")
            return

        print(f"共有 {len(badcases)} 个待处理的 badcase")
        print("输入 q 随时退出\n")

        processed = 0
        for badcase in badcases:
            if badcase.status == "pending":
                if process_badcase_interactive(badcase, recorder):
                    processed += 1

        print(f"\n处理完成，共处理 {processed} 个。")


if __name__ == "__main__":
    main()
