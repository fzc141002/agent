"""
交互式查询规划入口

用法:
    # 单次查询
    python -m total_qa.query --question "动态调度中资源召回的逻辑是什么？" --doc-dir total_qa/data

    # 交互模式 (反复输入问题)
    python -m total_qa.query --doc-dir total_qa/data --interactive

    # 同时生成 ThoughtTemplate
    python -m total_qa.query --question "..." --doc-dir total_qa/data --with-template
"""
from __future__ import annotations

import argparse
import logging
import os

from total_qa.config import ProjectConfig
from total_qa.engine.query_planner import QueryPlanner
from total_qa.llm_client import LLMClient
from total_qa.models.template import ThoughtTemplate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run_single_query(
    planner: QueryPlanner,
    question: str,
    with_template: bool = False,
    save_template: bool = False,
    template_dir: str | None = None,
    answer: str | None = None,
) -> None:
    """执行单次查询规划"""
    print(f"\n{'='*60}")
    print(f"问题: {question}")
    if answer:
        print(f"答案: {answer}")
    print(f"{'='*60}\n")

    if with_template:
        chain, template = planner.plan_to_template(
            question, planner._doc_dir or "total_qa/data", answer=answer
        )
    else:
        chain = planner.plan(question, planner._doc_dir or "total_qa/data")
        template = None

    if chain is None:
        print("规划失败，请检查文档目录或 API Key 设置。")
        return

    # 输出查询路径
    print(QueryPlanner.format_chain(chain))

    # 输出模板
    if template:
        print(f"\n{'─'*40}")
        print(f"生成的 ThoughtTemplate:")
        print(f"  名称: {template.template_name}")
        print(f"  描述: {template.description}")
        print(f"  推理流程: {template.reason_flow}")
        print(f"  输入变量: {template.input_vars}")
        print(f"  输出变量: {template.output_var}")

        # 保存模板
        if save_template:
            save_template_to_file(template, question, template_dir, answer)


def save_template_to_file(
    template: ThoughtTemplate,
    question: str,
    template_dir: str | None = None,
    answer: str | None = None,
) -> str:
    """
    保存模板到文件

    Args:
        template: 要保存的模板
        question: 原始问题（用于生成文件名）
        template_dir: 保存目录
        answer: 可选的标准答案

    Returns:
        保存的文件路径
    """
    import json
    import re
    from datetime import datetime

    # 默认保存目录
    if template_dir is None:
        template_dir = os.path.join(os.path.dirname(__file__), "data", "question_templates")

    # 确保目录存在
    os.makedirs(template_dir, exist_ok=True)

    # 生成文件名：时间戳 + 问题前缀
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 从问题中提取前缀（去除特殊字符）
    question_prefix = re.sub(r'[^\w一-鿿]', '', question)[:20]
    filename = f"template_{timestamp}_{question_prefix}.json"
    filepath = os.path.join(template_dir, filename)

    # 保存模板
    template_dict = {
        "template_id": template.template_id,
        "template_name": template.template_name,
        "description": template.description,
        "target_source": template.target_source,
        "reason_flow": template.reason_flow,
        "input_vars": template.input_vars,
        "output_var": template.output_var,
        "example": template.example,
        "source_question": question,
        "source_answer": answer,
        "created_at": datetime.now().isoformat(),
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(template_dict, f, ensure_ascii=False, indent=2)

    print(f"\n✓ 模板已保存: {filepath}")
    return filepath


def run_interactive(
    planner: QueryPlanner,
    with_template: bool = False,
    save_template: bool = False,
    template_dir: str | None = None,
) -> None:
    """交互模式"""
    print("\n=== TOTAL-QA 查询规划器 (交互模式) ===")
    print("输入问题，系统将从文档中梳理查询路径。输入 q 退出。\n")

    while True:
        try:
            question = input("问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出。")
            break

        if not question or question.lower() in ("q", "quit", "exit"):
            print("退出。")
            break

        run_single_query(planner, question, with_template, save_template, template_dir)
        print()


def main():
    parser = argparse.ArgumentParser(description="TOTAL-QA 查询规划器")
    parser.add_argument(
        "--question", "-q", type=str, default=None,
        help="要规划的问题"
    )
    parser.add_argument(
        "--doc-dir", type=str,
        default=os.path.join(os.path.dirname(__file__), "data"),
        help="文档目录路径 (默认: total_qa/data)"
    )
    parser.add_argument(
        "--interactive", "-i", action="store_true",
        help="交互模式，反复输入问题"
    )
    parser.add_argument(
        "--with-template", action="store_true",
        help="同时生成 ThoughtTemplate"
    )
    parser.add_argument(
        "--save-template", action="store_true",
        help="保存模板到 question_templates 目录"
    )
    parser.add_argument(
        "--template-dir", type=str, default=None,
        help="自定义模板保存目录 (默认: total_qa/data/question_templates)"
    )
    parser.add_argument(
        "--answer", "-a", type=str, default=None,
        help="标准答案（用于生成更高质量的模板）"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="详细日志"
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # 初始化
    config = ProjectConfig()
    llm = LLMClient(config.llm)
    planner = QueryPlanner(llm)

    # 缓存文档目录
    planner._doc_dir = args.doc_dir

    if args.interactive:
        run_interactive(planner, args.with_template, args.save_template, args.template_dir)
    elif args.question:
        run_single_query(planner, args.question, args.with_template, args.save_template, args.template_dir, args.answer)
    else:
        print("请提供 --question 或使用 --interactive 模式")
        print("示例: python -m total_qa.query -q '动态调度中资源召回的逻辑是什么？'")
        print("      python -m total_qa.query -i")


if __name__ == "__main__":
    main()