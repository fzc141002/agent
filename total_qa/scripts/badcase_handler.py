"""
Badcase 处理模块

处理无法匹配模板的问题，自动学习新模板

用法:
    # 处理所有 pending 的 badcase
    python -m total_qa.scripts.badcase_handler --process-all

    # 查看状态
    python -m total_qa.scripts.badcase_handler --status

    # 处理单个 badcase
    python -m total_qa.scripts.badcase_handler --id BC_20260529_001
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any

from total_qa.log_processor.indexer import LogIndexer
from total_qa.models.template import ThoughtTemplate, QueryStep
from total_qa.llm_client import LLMClient
from total_qa.config import ProjectConfig

logger = logging.getLogger(__name__)

BADCASE_DIR = os.path.join(os.path.dirname(__file__), "../data/badcase")
PENDING_DIR = os.path.join(BADCASE_DIR, "pending")
PROCESSED_DIR = os.path.join(BADCASE_DIR, "processed")
SUMMARY_FILE = os.path.join(BADCASE_DIR, "badcase_summary.json")
TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "../data/templates")


@dataclass
class BadcaseRecord:
    """Badcase 记录"""
    badcase_id: str
    question: str
    carrier_team: str
    date: str
    error: str
    created_at: str
    status: str = "pending"  # pending, processing, resolved, skipped, failed
    processed_at: str | None = None
    extracted_template_id: str | None = None
    resolved_answer: str | None = None
    skip_reason: str | None = None
    fail_reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> BadcaseRecord:
        return cls(**d)


class BadcaseRecorder:
    """Badcase 记录器"""

    def __init__(self):
        self._ensure_dirs()

    def _ensure_dirs(self):
        os.makedirs(PENDING_DIR, exist_ok=True)
        os.makedirs(PROCESSED_DIR, exist_ok=True)

    def record(self, question: str, carrier_team: str, date: str, error: str) -> BadcaseRecord:
        """记录一个 badcase"""
        # 生成 ID
        today = datetime.now().strftime("%Y%m%d")
        seq = self._get_next_seq(today)
        badcase_id = f"BC_{today}_{seq:03d}"

        record = BadcaseRecord(
            badcase_id=badcase_id,
            question=question,
            carrier_team=carrier_team,
            date=date,
            error=error,
            created_at=datetime.now().isoformat(),
        )

        # 保存到文件
        filepath = os.path.join(PENDING_DIR, f"{badcase_id}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(record.to_dict(), f, ensure_ascii=False, indent=2)

        # 更新汇总
        self._update_summary(added=True)

        logger.info(f"记录 badcase: {badcase_id}")
        return record

    def _get_next_seq(self, date_str: str) -> int:
        """获取下一个序号"""
        max_seq = 0
        for filename in os.listdir(PENDING_DIR):
            if filename.startswith(f"BC_{date_str}_"):
                try:
                    seq = int(filename.split("_")[2].replace(".json", ""))
                    max_seq = max(max_seq, seq)
                except (IndexError, ValueError):
                    pass
        return max_seq + 1

    def _update_summary(self, added: bool = False):
        """更新汇总文件"""
        summary = self._load_summary()
        if added:
            summary["total_count"] += 1
            summary["pending_count"] += 1
        summary["last_updated"] = datetime.now().isoformat()
        with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    def _load_summary(self) -> dict:
        """加载汇总文件"""
        if os.path.exists(SUMMARY_FILE):
            with open(SUMMARY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"total_count": 0, "pending_count": 0, "resolved_count": 0,
                "skipped_count": 0, "failed_count": 0, "last_updated": ""}

    def get_pending_badcases(self) -> list[BadcaseRecord]:
        """获取所有 pending 的 badcase"""
        badcases = []
        for filename in os.listdir(PENDING_DIR):
            if filename.endswith(".json"):
                filepath = os.path.join(PENDING_DIR, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    badcases.append(BadcaseRecord.from_dict(data))
        return sorted(badcases, key=lambda x: x.created_at)

    def update_badcase(self, record: BadcaseRecord):
        """更新 badcase 状态"""
        # 如果状态不再是 pending，移动到 processed 目录
        if record.status in ("resolved", "skipped", "failed"):
            old_path = os.path.join(PENDING_DIR, f"{record.badcase_id}.json")
            new_path = os.path.join(PROCESSED_DIR, f"{record.badcase_id}.json")

            # 写入新位置
            with open(new_path, "w", encoding="utf-8") as f:
                json.dump(record.to_dict(), f, ensure_ascii=False, indent=2)

            # 删除旧文件
            if os.path.exists(old_path):
                os.remove(old_path)

            # 更新汇总
            summary = self._load_summary()
            summary["pending_count"] -= 1
            if record.status == "resolved":
                summary["resolved_count"] += 1
            elif record.status == "skipped":
                summary["skipped_count"] += 1
            elif record.status == "failed":
                summary["failed_count"] += 1
            summary["last_updated"] = datetime.now().isoformat()
            with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        else:
            # 更新 pending 目录中的文件
            filepath = os.path.join(PENDING_DIR, f"{record.badcase_id}.json")
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(record.to_dict(), f, ensure_ascii=False, indent=2)


class BadcaseProcessor:
    """Badcase 处理器 - 使用 LLM 分析并生成模板"""

    # 可用实体类型及其字段
    ENTITY_INFO = {
        "driver": {
            "key_fields": ["driverCode", "driverName"],
            "queryable_fields": [
                "driverName", "driverCode", "groupName", "attendanceStatus",
                "workTime1Json.startTime", "workTime1Json.endTime",
                "workTime2Json.startTime", "workTime2Json.endTime",
            ],
            "description": "司机信息，包含班次、工作时间、出勤状态等"
        },
        "task_block": {
            "key_fields": ["id", "carrierDriverCode"],
            "queryable_fields": [
                "id", "beginNodeName", "endNodeName", "planDepartTime",
                "vehicleNumber", "carrierDriverCode",
            ],
            "description": "任务块，包含线路、时间、车辆、司机等"
        },
        "work_group": {
            "key_fields": ["groupName"],
            "queryable_fields": ["groupName", "groupId"],
            "description": "班组信息"
        }
    }

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm
        self.recorder = BadcaseRecorder()

    def process(self, badcase: BadcaseRecord) -> BadcaseRecord:
        """处理单个 badcase"""
        logger.info(f"处理 badcase: {badcase.badcase_id}")

        # 更新状态为处理中
        badcase.status = "processing"
        badcase.processed_at = datetime.now().isoformat()
        self.recorder.update_badcase(badcase)

        try:
            # 1. 使用 LLM 分析问题
            analysis = self._analyze_question(badcase.question)

            if not analysis.get("relevant", False):
                badcase.status = "skipped"
                badcase.skip_reason = analysis.get("reason", "问题与日志数据无关")
                self.recorder.update_badcase(badcase)
                return badcase

            # 2. 生成模板
            template = self._generate_template(badcase, analysis)
            if not template:
                badcase.status = "failed"
                badcase.fail_reason = "无法生成有效模板"
                self.recorder.update_badcase(badcase)
                return badcase

            # 3. 验证模板
            is_valid, answer = self._validate_template(template, badcase)
            if not is_valid:
                badcase.status = "failed"
                badcase.fail_reason = "模板验证失败"
                self.recorder.update_badcase(badcase)
                return badcase

            # 4. 保存模板
            self._save_template(template)
            badcase.extracted_template_id = template.template_id

            # 5. 记录答案
            badcase.resolved_answer = str(answer)
            badcase.status = "resolved"
            self.recorder.update_badcase(badcase)

            logger.info(f"badcase 已解决: {badcase.badcase_id}, 模板: {template.template_id}")
            return badcase

        except Exception as e:
            logger.error(f"处理 badcase 失败: {e}")
            badcase.status = "failed"
            badcase.fail_reason = str(e)
            self.recorder.update_badcase(badcase)
            return badcase

    def _analyze_question(self, question: str) -> dict:
        """使用 LLM 分析问题"""
        if not self.llm:
            # 无 LLM，使用简单规则
            return self._rule_based_analysis(question)

        entity_info_str = json.dumps(self.ENTITY_INFO, ensure_ascii=False, indent=2)

        prompt = f"""你是一个问题分析助手。用户提出了一个无法匹配模板的问题，请分析这个问题是否可以从日志数据中找到答案。

问题: {question}

可用的日志实体类型:
{entity_info_str}

请分析:
1. 这个问题是否与日志数据相关？（如询问天气、股价等与日志无关的问题应标记为不相关）
2. 如果相关，需要查询哪个实体类型？需要什么字段？输入变量是什么？

返回 JSON 格式:
{{
  "relevant": true 或 false,
  "reason": "判断原因",
  "entity_type": "实体类型（如 driver, task_block, work_group）",
  "query_intent": "查询意图描述",
  "input_vars": ["输入变量列表，如 driverName"],
  "output_field": "输出字段，如 groupName",
  "suggested_template_name": "建议的模板名称",
  "suggested_description": "建议的模板描述"
}}

只返回 JSON，不要其他内容。"""

        try:
            response = self.llm.chat("你是一个问题分析助手。", prompt)
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            logger.error(f"LLM 分析失败: {e}")

        return {"relevant": False, "reason": "LLM 分析失败"}

    def _rule_based_analysis(self, question: str) -> dict:
        """基于规则的问题分析（无 LLM 时使用）"""
        # 检测明显不相关的问题
        irrelevant_keywords = ["天气", "股价", "股票", "汇率", "新闻", "电影", "音乐"]
        for kw in irrelevant_keywords:
            if kw in question:
                return {"relevant": False, "reason": f"问题包含与日志无关的关键词: {kw}"}

        # 司机编码查询
        match = re.search(r"(.+?)的?(司机编码|编码|driverCode)是?什么", question)
        if match:
            return {
                "relevant": True,
                "entity_type": "driver",
                "query_intent": "查询司机编码",
                "input_vars": ["driverName"],
                "output_field": "driverCode",
                "suggested_template_name": "司机编码查询",
                "suggested_description": "根据司机姓名查询司机编码"
            }

        # 司机班次查询
        match = re.search(r"(.+?)(今天)?排什么班", question)
        if match:
            return {
                "relevant": True,
                "entity_type": "driver",
                "query_intent": "查询司机班次",
                "input_vars": ["driverName"],
                "output_field": "groupName",
                "suggested_template_name": "司机班次查询",
                "suggested_description": "根据司机姓名查询班次"
            }

        # 司机上班时间
        match = re.search(r"(.+?)(今天)?几点上班", question)
        if match:
            return {
                "relevant": True,
                "entity_type": "driver",
                "query_intent": "查询司机上班时间",
                "input_vars": ["driverName"],
                "output_field": "workTime1Json.startTime",
                "suggested_template_name": "司机上班时间查询",
                "suggested_description": "根据司机姓名查询上班时间"
            }

        # 司机下班时间
        match = re.search(r"(.+?)(今天)?几点下班", question)
        if match:
            return {
                "relevant": True,
                "entity_type": "driver",
                "query_intent": "查询司机下班时间",
                "input_vars": ["driverName"],
                "output_field": "workTime1Json.endTime",
                "suggested_template_name": "司机下班时间查询",
                "suggested_description": "根据司机姓名查询下班时间"
            }

        # 司机出勤状态
        match = re.search(r"(.+?)(今天)?有没有上班", question)
        if match:
            return {
                "relevant": True,
                "entity_type": "driver",
                "query_intent": "查询司机出勤状态",
                "input_vars": ["driverName"],
                "output_field": "attendanceStatus",
                "suggested_template_name": "司机出勤状态查询",
                "suggested_description": "根据司机姓名查询出勤状态"
            }

        # 任务块查询
        match = re.search(r"任务块(\d+).*?(司机|分配给谁)", question)
        if match:
            return {
                "relevant": True,
                "entity_type": "task_block",
                "query_intent": "查询任务块司机",
                "input_vars": ["id"],
                "output_field": "carrierDriverCode",
                "suggested_template_name": "任务块司机查询",
                "suggested_description": "根据任务块ID查询分配的司机"
            }

        # 任务块线路
        match = re.search(r"任务块(\d+).*?(从哪里|到哪|线路|路线)", question)
        if match:
            return {
                "relevant": True,
                "entity_type": "task_block",
                "query_intent": "查询任务块线路",
                "input_vars": ["id"],
                "output_field": "beginNodeName,endNodeName",
                "suggested_template_name": "任务块线路查询",
                "suggested_description": "根据任务块ID查询线路"
            }

        # 无法判断
        return {"relevant": False, "reason": "无法通过规则分析问题意图"}

    def _generate_template(self, badcase: BadcaseRecord, analysis: dict) -> ThoughtTemplate | None:
        """根据分析结果生成模板"""
        entity_type = analysis.get("entity_type", "")
        input_vars = analysis.get("input_vars", [])
        output_field = analysis.get("output_field", "")

        if not entity_type or not output_field:
            return None

        # 构建 query_steps
        query_steps = []

        # 第一步：查询实体
        if input_vars:
            var_name = input_vars[0]
            # 确定查询字段
            if var_name == "driverName":
                field_name = "driverName"
            elif var_name == "driverCode":
                field_name = "driverCode"
            elif var_name == "id":
                field_name = "id"
            else:
                field_name = var_name

            query_steps.append(QueryStep(
                action="query",
                entity_type=entity_type,
                field_name=field_name,
                field_value=f"{{{var_name}}}",
                description=f"根据 {var_name} 查询 {entity_type} 信息"
            ))

        # 第二步：提取字段
        query_steps.append(QueryStep(
            action="extract",
            entity_type=entity_type,
            field_name=output_field,
            description=f"获取 {output_field} 字段值"
        ))

        template = ThoughtTemplate(
            template_name=analysis.get("suggested_template_name", "自动生成模板"),
            description=analysis.get("suggested_description", "从 badcase 自动提取的模板"),
            target_source=entity_type,
            query_steps=query_steps,
            input_vars=input_vars,
            output_var=output_field,
            examples=[badcase.question],
            source_question=badcase.question,
            source_answer="",
        )

        return template

    def _validate_template(self, template: ThoughtTemplate, badcase: BadcaseRecord) -> tuple[bool, Any]:
        """验证模板是否能产生有效答案"""
        # 加载日志数据
        log_path = f"total_qa/data/logs/{badcase.carrier_team}/{badcase.date}.log"
        if not os.path.exists(log_path):
            return False, None

        indexer = LogIndexer()
        indexer.build_index(log_path)

        # 从问题中提取变量值
        variables = self._extract_variables(badcase.question, template.input_vars)
        if not variables:
            return False, None

        # 执行查询
        for step in template.query_steps:
            if step.action == "query":
                field_value = step.field_value
                if field_value.startswith("{") and field_value.endswith("}"):
                    var_name = field_value[1:-1]
                    field_value = variables.get(var_name, "")

                entities = indexer.query(step.entity_type, step.field_name, field_value)
                if not entities:
                    return False, None

                current_data = entities[0].get("fields", {})

            elif step.action == "extract":
                value = self._get_field_value(current_data, step.field_name)
                if value is not None:
                    return True, value

        return False, None

    def _extract_variables(self, question: str, input_vars: list[str]) -> dict:
        """从问题中提取变量值"""
        variables = {}

        for var_name in input_vars:
            if var_name == "driverName":
                # 尝试多种模式提取司机姓名
                # 模式1: "张士成今天排什么班" -> 张士成
                match = re.match(r"(.+?)(今天)?(排什么班|几点上班|几点下班|有没有上班)", question)
                if match:
                    variables["driverName"] = match.group(1)
                    continue
                # 模式2: "张士成的司机编码是什么" -> 张士成
                match = re.match(r"(.+?)的?(司机编码|编码|driverCode|班次|出勤)", question)
                if match:
                    variables["driverName"] = match.group(1)
                    continue
                # 模式3: 简单开头匹配
                match = re.match(r"(.+?)(今天|的|是)", question)
                if match:
                    name = match.group(1)
                    # 过滤掉太短或太长的
                    if 2 <= len(name) <= 10:
                        variables["driverName"] = name
            elif var_name == "id":
                # 尝试提取 ID
                match = re.search(r"任务块(\d+)", question)
                if match:
                    variables["id"] = match.group(1)
                else:
                    match = re.search(r"(\d+)", question)
                    if match:
                        variables["id"] = match.group(1)

        return variables

    def _get_field_value(self, data: dict, path: str) -> Any:
        """获取嵌套字段值"""
        if not data or not path:
            return None
        parts = path.split(".")
        value = data
        for part in parts:
            if isinstance(value, dict):
                value = value.get(part)
            else:
                return None
        return value

    def _save_template(self, template: ThoughtTemplate):
        """保存模板到文件"""
        # 加载现有模板
        template_file = os.path.join(TEMPLATE_DIR, "single_step_templates.json")
        templates = []
        if os.path.exists(template_file):
            with open(template_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                templates = [ThoughtTemplate.from_dict(t) for t in data]

        # 检查是否已存在相似模板
        for existing in templates:
            if existing.template_name == template.template_name:
                # 添加示例
                if template.source_question not in existing.examples:
                    existing.examples.append(template.source_question)
                existing.hit_count += 1
                existing.score = existing.hit_count - existing.miss_count
                break
        else:
            # 新模板
            template.hit_count = 1
            template.score = 1
            templates.append(template)

        # 保存
        os.makedirs(TEMPLATE_DIR, exist_ok=True)
        with open(template_file, "w", encoding="utf-8") as f:
            json.dump([t.to_dict() for t in templates], f, ensure_ascii=False, indent=2)

        logger.info(f"模板已保存: {template.template_id}")


def process_badcase_async(badcase: BadcaseRecord, use_llm: bool = False):
    """异步处理 badcase"""
    llm = None
    if use_llm:
        try:
            config = ProjectConfig()
            llm = LLMClient(config.llm)
        except Exception as e:
            logger.warning(f"无法初始化 LLM: {e}")

    processor = BadcaseProcessor(llm)
    processor.process(badcase)


class BadcaseManager:
    """Badcase 管理器 - 提供统一入口"""

    def __init__(self, use_llm: bool = False):
        self.recorder = BadcaseRecorder()
        self.use_llm = use_llm
        self._llm = None

        if use_llm:
            try:
                config = ProjectConfig()
                self._llm = LLMClient(config.llm)
            except Exception as e:
                logger.warning(f"无法初始化 LLM: {e}")

    def record_and_process_async(self, question: str, carrier_team: str, date: str, error: str):
        """记录 badcase 并异步处理"""
        # 记录
        record = self.recorder.record(question, carrier_team, date, error)

        # 异步处理
        thread = threading.Thread(
            target=process_badcase_async,
            args=(record, self.use_llm)
        )
        thread.daemon = True
        thread.start()

        return record

    def record_only(self, question: str, carrier_team: str, date: str, error: str) -> BadcaseRecord:
        """只记录 badcase，不自动处理（供后续手动处理）"""
        record = self.recorder.record(question, carrier_team, date, error)
        logger.info(f"badcase 已记录（未自动处理）: {record.badcase_id}")
        return record

    def process_all_pending(self):
        """处理所有 pending 的 badcase"""
        badcases = self.recorder.get_pending_badcases()
        processor = BadcaseProcessor(self._llm)

        for badcase in badcases:
            if badcase.status == "pending":
                processor.process(badcase)

    def get_status(self) -> dict:
        """获取 badcase 状态"""
        return self.recorder._load_summary()


def main():
    parser = argparse.ArgumentParser(description="Badcase 处理")
    parser.add_argument(
        "--process-all", action="store_true",
        help="处理所有 pending 的 badcase"
    )
    parser.add_argument(
        "--status", action="store_true",
        help="查看 badcase 状态"
    )
    parser.add_argument(
        "--id", type=str, default=None,
        help="处理指定 ID 的 badcase"
    )
    parser.add_argument(
        "--use-llm", action="store_true",
        help="使用 LLM 分析问题"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="详细日志"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    manager = BadcaseManager(use_llm=args.use_llm)

    if args.status:
        status = manager.get_status()
        print("\nBadcase 状态:")
        print(f"  总数: {status.get('total_count', 0)}")
        print(f"  待处理: {status.get('pending_count', 0)}")
        print(f"  已解决: {status.get('resolved_count', 0)}")
        print(f"  已跳过: {status.get('skipped_count', 0)}")
        print(f"  已失败: {status.get('failed_count', 0)}")
        print(f"  最后更新: {status.get('last_updated', 'N/A')}")

        # 列出 pending 的 badcase
        badcases = manager.recorder.get_pending_badcases()
        if badcases:
            print("\n待处理的问题:")
            for bc in badcases:
                print(f"  - [{bc.badcase_id}] {bc.question}")

    elif args.process_all:
        print("开始处理所有 pending 的 badcase...")
        manager.process_all_pending()
        print("处理完成")

    elif args.id:
        # 处理指定 ID
        filepath = os.path.join(PENDING_DIR, f"{args.id}.json")
        if not os.path.exists(filepath):
            print(f"未找到 badcase: {args.id}")
            return

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            badcase = BadcaseRecord.from_dict(data)

        processor = BadcaseProcessor(manager._llm)
        result = processor.process(badcase)
        print(f"处理结果: {result.status}")
        if result.resolved_answer:
            print(f"答案: {result.resolved_answer}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
