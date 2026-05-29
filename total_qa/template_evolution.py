"""
模板进化管理器 — 管理模板进化的完整生命周期

目录结构:
  data/evolution/
  ├── 20260527_司机未分配任务/
  │   ├── 00_input.json           # 输入：问题+答案
  │   ├── 01_steps_chain.json     # 步骤链推导
  │   ├── 02_seed_templates.json  # 种子模板
  │   ├── iter1/                  # 迭代1
  │   │   ├── eval_result.json    # 评估结果
  │   │   ├── feedback.json       # 反馈
  │   │   └── updated.json        # 更新后的模板
  │   ├── iter2/                  # 迭代2
  │   └── final_template.json     # 最终模板
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from total_qa.config import ProjectConfig
from total_qa.llm_client import LLMClient
from total_qa.models.document import Document
from total_qa.models.query_trace import HumanChain, QueryTrace, TraceStep
from total_qa.models.template import ThoughtTemplate
from total_qa.indexer import PartitionIndexer, Retriever
from total_qa.template_builder import HumanChainBuilder, TemplateMerger
from total_qa.template_updater import TemplateScorer, TextGradientFeedback, TemplateUpdater

logger = logging.getLogger(__name__)


@dataclass
class EvolutionRun:
    """单次进化运行"""
    run_id: str                           # 20260527_司机未分配任务
    question: str
    answer: str
    steps_chain: list[dict] = field(default_factory=list)
    seed_templates: list[ThoughtTemplate] = field(default_factory=list)
    iterations: list[dict] = field(default_factory=list)  # 每次迭代的结果
    final_templates: list[ThoughtTemplate] = field(default_factory=list)

    @property
    def run_dir(self) -> str:
        """进化运行的目录"""
        return self.run_id


class TemplateEvolutionManager:
    """
    模板进化管理器

    管理从问题到最终模板的完整进化过程
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        config: ProjectConfig | None = None,
    ):
        self.llm = llm or LLMClient()
        self.config = config or ProjectConfig()
        self.evolution_dir = os.path.join(
            os.path.dirname(__file__), "data", "evolution"
        )
        os.makedirs(self.evolution_dir, exist_ok=True)

    def evolve(
        self,
        question: str,
        answer: str,
        documents: list[Document] | None = None,
        partition_name: str = "default",
        max_iterations: int = 2,
    ) -> EvolutionRun:
        """
        执行完整的模板进化流程

        Args:
            question: 问题
            answer: 答案
            documents: 可选的文档列表（用于检索）
            partition_name: 文档分区名称
            max_iterations: 最大迭代次数

        Returns:
            EvolutionRun 包含完整的进化过程
        """
        # 1. 创建运行目录
        run = self._create_run(question, answer)
        run_dir = os.path.join(self.evolution_dir, run.run_dir)
        os.makedirs(run_dir, exist_ok=True)

        logger.info(f"开始进化: {run.run_id}")

        # 2. 保存输入
        self._save_json(run_dir, "00_input.json", {
            "question": question,
            "answer": answer,
            "partition_name": partition_name,
            "created_at": datetime.now().isoformat(),
        })

        # 3. 推导步骤链
        logger.info("Step 1: 推导步骤链...")
        steps_chain = self._derive_steps_chain(question, answer)
        run.steps_chain = steps_chain
        self._save_json(run_dir, "01_steps_chain.json", {
            "steps": steps_chain,
            "derived_at": datetime.now().isoformat(),
        })

        # 4. 生成种子模板
        logger.info("Step 2: 生成种子模板...")
        human_chain = HumanChain(query=question, steps=steps_chain, answer=answer)
        builder = HumanChainBuilder(self.llm, self.config.template)
        seed_templates = builder.build_from_chains([human_chain])
        run.seed_templates = seed_templates
        self._save_templates(run_dir, "02_seed_templates.json", seed_templates)

        # 5. 构建索引
        indexer, retriever = self._build_index(documents, partition_name)

        # 6. 准备验证集
        eval_traces = [QueryTrace(
            query=question,
            steps=[TraceStep(
                step=1,
                sub_query=steps_chain[0].get("sub_query", "") if steps_chain else "",
                target_source=partition_name,
            )],
            final_answer=answer,
            source="human",
        )]

        # 7. 迭代更新
        scorer = TemplateScorer(self.llm, retriever, self.config.template)
        feedback_gen = TextGradientFeedback(self.llm, retriever, self.config.template)
        updater = TemplateUpdater(self.llm, self.config.template)

        current_templates = seed_templates

        for iteration in range(1, max_iterations + 1):
            logger.info(f"Iteration {iteration}/{max_iterations}")

            iter_dir = os.path.join(run_dir, f"iter{iteration}")
            os.makedirs(iter_dir, exist_ok=True)

            # 评估
            current_templates = scorer.score_templates(current_templates, eval_traces)
            eval_result = self._templates_to_dicts(current_templates)
            self._save_json(iter_dir, "eval_result.json", eval_result)

            # 获取低效模板
            low_performing = scorer.get_low_performing(current_templates)

            if not low_performing:
                logger.info("无低效模板，迭代结束")
                break

            # 生成反馈
            low_performing = feedback_gen.generate_feedback(low_performing, eval_traces)
            feedback_data = [{
                "template_id": t.template_id,
                "template_name": t.template_name,
                "score": t.score,
                "decision": t.decision.value if t.decision else None,
                "feedback": t.feedback,
            } for t in low_performing]
            self._save_json(iter_dir, "feedback.json", feedback_data)

            # 执行更新
            for lp in low_performing:
                for i, t in enumerate(current_templates):
                    if t.template_id == lp.template_id:
                        current_templates[i] = lp
                        break

            current_templates = updater.update(current_templates)
            self._save_templates(iter_dir, "updated.json", current_templates)

            # 记录迭代
            run.iterations.append({
                "iteration": iteration,
                "eval_result": eval_result,
                "feedback": feedback_data,
                "updated_count": len(current_templates),
            })

        # 8. 保存最终模板
        run.final_templates = current_templates
        self._save_templates(run_dir, "final_template.json", current_templates)

        logger.info(f"进化完成: {run.run_id}, 最终模板数: {len(current_templates)}")
        return run

    def _create_run(self, question: str, answer: str) -> EvolutionRun:
        """创建新的进化运行"""
        # 生成 run_id: 日期_问题摘要
        date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 从问题中提取摘要（前20个字符）
        summary = question[:20].replace("?", "").replace("？", "").strip()
        # 移除特殊字符
        summary = "".join(c for c in summary if c.isalnum() or '一' <= c <= '鿿')
        run_id = f"{date_str}_{summary}"

        return EvolutionRun(
            run_id=run_id,
            question=question,
            answer=answer,
        )

    def _derive_steps_chain(self, question: str, answer: str) -> list[dict]:
        """推导步骤链"""
        prompt = f"""根据问题和答案，推导出解决问题的步骤链。

问题: {question}
答案: {answer}

请推导出从问题到答案的查询步骤链。每个步骤包含:
1. sub_query: 子问题
2. target_source: 数据来源 (如 "driver_schedule" 表示司机排班数据)
3. action: 执行的动作

返回 JSON 格式:
{{
  "steps": [
    {{"sub_query": "...", "target_source": "...", "action": "..."}}
  ]
}}"""

        result = self.llm.chat_json(
            "你是调度系统领域专家，擅长分析问题解决的步骤链。",
            prompt,
            temperature=0.3
        )
        return result.get("steps", [])

    def _build_index(
        self,
        documents: list[Document] | None,
        partition_name: str,
    ) -> tuple[PartitionIndexer, Retriever]:
        """构建索引"""
        indexer = PartitionIndexer(self.config.indexer)

        if documents:
            indexer.add_partition_by_name(partition_name)
            partition = indexer.get_partition_by_name(partition_name)

            for doc in documents:
                if partition:
                    doc.partition_id = partition.partition_id
                indexer.add_document(doc)

            indexer.build_index()

        retriever = Retriever(indexer, self.config.indexer)
        return indexer, retriever

    def _save_json(self, dir_path: str, filename: str, data: Any) -> None:
        """保存 JSON 文件"""
        filepath = os.path.join(dir_path, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.debug(f"保存: {filepath}")

    def _save_templates(
        self, dir_path: str, filename: str, templates: list[ThoughtTemplate]
    ) -> None:
        """保存模板列表"""
        data = [t.to_dict() for t in templates]
        self._save_json(dir_path, filename, data)

    def _templates_to_dicts(self, templates: list[ThoughtTemplate]) -> list[dict]:
        """模板列表转字典"""
        return [{
            "template_id": t.template_id,
            "template_name": t.template_name,
            "target_source": t.target_source,
            "score": t.score,
            "hit_count": t.hit_count,
            "miss_count": t.miss_count,
        } for t in templates]

    def list_runs(self) -> list[str]:
        """列出所有进化运行"""
        runs = []
        for name in os.listdir(self.evolution_dir):
            if os.path.isdir(os.path.join(self.evolution_dir, name)):
                runs.append(name)
        return sorted(runs, reverse=True)

    def load_run(self, run_id: str) -> dict:
        """加载某次进化的完整数据"""
        run_dir = os.path.join(self.evolution_dir, run_id)
        if not os.path.isdir(run_dir):
            raise ValueError(f"运行不存在: {run_id}")

        data = {"run_id": run_id}

        # 加载各阶段数据
        files = {
            "input": "00_input.json",
            "steps_chain": "01_steps_chain.json",
            "seed_templates": "02_seed_templates.json",
            "final_template": "final_template.json",
        }

        for key, filename in files.items():
            filepath = os.path.join(run_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    data[key] = json.load(f)

        # 加载迭代数据
        iterations = []
        for name in sorted(os.listdir(run_dir)):
            if name.startswith("iter"):
                iter_dir = os.path.join(run_dir, name)
                iter_data = {"iteration": name}
                for fname in ["eval_result.json", "feedback.json", "updated.json"]:
                    fpath = os.path.join(iter_dir, fname)
                    if os.path.exists(fpath):
                        with open(fpath, "r", encoding="utf-8") as f:
                            iter_data[fname.replace(".json", "")] = json.load(f)
                iterations.append(iter_data)
        data["iterations"] = iterations

        return data


def evolve_template(
    question: str,
    answer: str,
    documents: list[Document] | None = None,
    partition_name: str = "default",
    max_iterations: int = 2,
) -> EvolutionRun:
    """
    便捷函数：执行模板进化

    Args:
        question: 问题
        answer: 答案
        documents: 可选的文档列表
        partition_name: 分区名称
        max_iterations: 最大迭代次数

    Returns:
        EvolutionRun 进化结果
    """
    manager = TemplateEvolutionManager()
    return manager.evolve(
        question=question,
        answer=answer,
        documents=documents,
        partition_name=partition_name,
        max_iterations=max_iterations,
    )
