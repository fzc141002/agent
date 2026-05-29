"""
日志数据查询入口 — 模板驱动

用法:
    # 单次查询
    python -m total_qa.scripts.log_query --carrier-team 010L052 --date 2026-05-28 --question "张士成今天排什么班？"

    # 交互模式
    python -m total_qa.scripts.log_query --carrier-team 010L052 --date 2026-05-28 --interactive
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re

from total_qa.log_processor.indexer import LogIndexer
from total_qa.models.template import ThoughtTemplate, QueryStep
from total_qa.llm_client import LLMClient
from total_qa.config import ProjectConfig
from total_qa.scripts.badcase_handler import BadcaseManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


class TemplateRegistry:
    """模板注册表"""

    def __init__(self, template_dir: str = "total_qa/data/templates"):
        self.template_dir = template_dir
        self.templates: list[ThoughtTemplate] = []
        self._load_templates()

    def _load_templates(self):
        """加载所有模板"""
        for filename in ["single_step_templates.json", "multi_step_templates.json"]:
            filepath = os.path.join(self.template_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for t in data:
                        self.templates.append(ThoughtTemplate.from_dict(t))

        logger.info(f"加载 {len(self.templates)} 个模板")

    def get_template_list_for_llm(self) -> list[dict]:
        """获取供 LLM 选择的模板列表"""
        return [
            {
                "template_id": t.template_id,
                "template_name": t.template_name,
                "description": t.description,
                "input_vars": t.input_vars,
                "examples": t.examples[:3],  # 最多3个示例
            }
            for t in self.templates
        ]

    def get_template_by_id(self, template_id: str) -> ThoughtTemplate | None:
        """根据 ID 获取模板"""
        for t in self.templates:
            if t.template_id == template_id:
                return t
        return None


class LogQueryEngine:
    """日志查询引擎 — 模板驱动"""

    def __init__(self, carrier_team: str, date: str, use_llm: bool = False, badcase_auto_process: bool = True):
        self.carrier_team = carrier_team
        self.date = date
        self.log_path = f"total_qa/data/logs/{carrier_team}/{date}.log"
        self.indexer = LogIndexer()
        self.registry = TemplateRegistry()
        self._loaded = False

        # LLM 客户端
        self.use_llm = use_llm
        self.llm = None
        if use_llm:
            config = ProjectConfig()
            self.llm = LLMClient(config.llm)

        # Badcase 管理
        self.badcase_auto_process = badcase_auto_process
        self.badcase_manager = BadcaseManager(use_llm=use_llm)

    def load_data(self) -> bool:
        """加载数据"""
        if self._loaded:
            return True

        if not os.path.exists(self.log_path):
            print(f"错误: 日志文件不存在: {self.log_path}")
            return False

        logger.info(f"加载数据: {self.log_path}")
        self.indexer.build_index(self.log_path)
        self._loaded = True

        stats = self.indexer.get_stats()
        print(f"\n数据加载完成:")
        for etype, info in stats.items():
            print(f"  - {etype}: {info['total_entities']} 条")

        return True

    def query(self, question: str) -> dict:
        """执行查询"""
        if not self._loaded:
            if not self.load_data():
                return {"error": "数据加载失败"}

        # 0. 问题改写（如果启用 LLM）
        original_question = question
        if self.llm:
            question = self._rewrite_question(question)
            logger.info(f"问题改写: '{original_question}' -> '{question}'")

        # 1. 选择模板
        template, variables = self._select_template(question)
        if not template:
            # 记录 badcase 并异步处理
            if self.badcase_auto_process:
                self.badcase_manager.record_and_process_async(
                    question=original_question,
                    carrier_team=self.carrier_team,
                    date=self.date,
                    error="无法匹配模板"
                )
            return {"error": "无法匹配模板", "question": original_question, "badcase_recorded": True}

        # 保存原始问题
        variables["_original_question"] = original_question

        # 2. 执行查询步骤
        result = self._execute_template(template, variables)
        result["template"] = template.template_name
        result["template_id"] = template.template_id
        result["question"] = original_question

        # 3. 使用 LLM 组织自然语言答案
        if self.llm:
            result["answer"] = self._generate_answer(original_question, result)

        return result

    def _rewrite_question(self, question: str) -> str:
        """使用 LLM 改写问题为标准格式"""
        system_prompt = """你是一个问题标准化助手。将用户的口语化问题改写为标准查询格式。

规则：
- 保留核心意图，补充缺失的时间（默认"今天"）
- 修正错别字
- 统一表述方式
- 提取关键实体（司机编码、司机姓名、任务块ID等）
- 如果问题已经很标准，直接返回原问题
- 只返回改写后的问题，不要其他内容

示例：
"张士成来了没？" -> "张士成今天上班了吗？"
"庞天旺几点钟上班啊" -> "庞天旺今天几点上班？"
"为什么给 gaobaolin1 分发了亳州利辛站的任务？" -> "查询司机 gaobaolin1 的任务分配情况"""""

        user_prompt = f"用户问题：{question}\n\n标准问题："

        try:
            rewritten = self.llm.chat(system_prompt, user_prompt)
            # 清理可能的多余内容
            rewritten = rewritten.strip().strip('"').strip('。')
            return rewritten if rewritten else question
        except Exception as e:
            logger.error(f"问题改写失败: {e}")
            return question

    def _generate_answer(self, question: str, result: dict) -> str:
        """使用 LLM 生成自然语言答案"""
        # 构建上下文信息
        context_parts = []

        # 查询步骤
        if result.get("query_steps"):
            context_parts.append("查询步骤:")
            for i, step in enumerate(result["query_steps"], 1):
                context_parts.append(f"  {i}. {step['description']}: {step.get('result', '')}")

        # 收集的数据
        data_context = ""
        if result.get("data"):
            data = result["data"]
            if isinstance(data, list):
                # 任务块列表
                context_parts.append(f"\n查询到的数据: {len(data)} 条记录")
                data_items = []
                for i, item in enumerate(data[:10]):  # 最多显示10条
                    item_str = json.dumps(item, ensure_ascii=False)
                    context_parts.append(f"  {i+1}. {item_str[:300]}")
                    data_items.append(item)
                data_context = json.dumps(data_items, ensure_ascii=False, indent=2)
            else:
                context_parts.append(f"\n查询到的数据: {json.dumps(data, ensure_ascii=False)}")
                data_context = json.dumps(data, ensure_ascii=False)

        # 原始答案（字段值）
        if result.get("raw_answer"):
            context_parts.append(f"\n字段值: {result['raw_answer']}")

        # 实体信息
        if result.get("entities"):
            entities_str = ", ".join([str(e) for e in result["entities"]])
            context_parts.append(f"\n相关实体: {entities_str}")

        # 获取司机里程排名信息（如果涉及司机查询）
        mileage_context = ""
        if "driver" in str(result.get("entities", [])) or "driverCode" in str(result.get("data", {})):
            # 尝试获取司机编码
            driver_code = None
            if result.get("data"):
                data = result["data"]
                if isinstance(data, dict):
                    driver_code = data.get("driverCode")
                elif isinstance(data, list) and data:
                    driver_code = data[0].get("carrierDriverCode")
            if driver_code:
                ranking = self._get_driver_mileage_ranking(driver_code)
                if ranking:
                    # 判断是里程较少还是较多
                    if ranking['rank'] <= ranking['total_drivers'] // 3:
                        mileage_level = "较少（排名靠前）"
                    elif ranking['rank'] >= ranking['total_drivers'] * 2 // 3:
                        mileage_level = "较多（排名靠后）"
                    else:
                        mileage_level = "中等"

                    mileage_context = f"""
【司机里程排名信息】
- 司机编码: {ranking['driver_code']}
- 累积里程: {ranking['cumulative_mileage']} km
- 里程排名: 第 {ranking['rank']} 名 / 共 {ranking['total_drivers']} 名司机（{mileage_level}）
- 排名规则: 按里程升序排列，第1名里程最少，第{ranking['total_drivers']}名里程最多
- 里程范围: 最少 {ranking['mileage_range']['min']} km，最多 {ranking['mileage_range']['max']} km
"""
                    context_parts.append(mileage_context)

                # 获取本次任务分配的里程信息
                assignment = self._get_driver_assignment_info(driver_code)
                if assignment:
                    # 计算分配前的里程（分配后累积里程 - 本次分配里程）
                    pre_assign_mileage = assignment['cumulative_mileage'] - assignment['assigned_mileage'] if assignment['cumulative_mileage'] and assignment['assigned_mileage'] else None
                    assignment_context = f"""
【本次任务分配信息】
- 任务数量: {assignment['task_count']} 个
- 本次分配任务总里程: {assignment['assigned_mileage']} km
- 分配前累积里程: {pre_assign_mileage:.1f} km（估算）
- 分配后累积里程: {assignment['cumulative_mileage']} km
- 出勤天数: {assignment['work_days']} 天
"""
                    context_parts.append(assignment_context)

        context = "\n".join(context_parts) if context_parts else "未查询到数据"

        # 检索算法文档（针对"为什么"类问题）
        doc_context = ""
        if "为什么" in question or "原因" in question or "里程" in question:
            from total_qa.docs_retriever import DocsRetriever
            retriever = DocsRetriever()
            doc_context = retriever.retrieve(question)

        # 构建系统提示
        system_prompt = """你是一个数据分析助手。根据用户问题、查询到的数据和算法文档，生成客观的分析回答。

重要规则：
1. **先展示数据**：回答必须先客观展示查询到的数据事实，包括具体数值、排名、对比等
2. **再给分析建议**：在数据基础上，给出可能的原因分析，但使用"可能是因为"、"建议考虑"等表述，不要给出确定性结论
3. **引用算法知识**：如果涉及"为什么"类问题，引用算法文档中的规则进行解释
4. **里程排名解释**：如果提供了里程排名信息，说明排名含义（排名越靠前，里程越少，越容易被分配长距离任务）

回答格式：
【数据摘要】
- 列出关键数据点（里程、排名、任务数等）

【分析建议】
- 基于数据的可能原因分析
- 引用算法规则（如有）"""

        # 构建用户提示
        user_prompt = f"""用户问题: {question}

查询结果:
{context}
"""
        if doc_context:
            user_prompt += f"""
相关算法知识:
{doc_context}
"""

        user_prompt += "\n请根据以上信息回答用户问题，先展示数据再给出分析建议:"

        try:
            answer = self.llm.chat(system_prompt, user_prompt)
            return answer
        except Exception as e:
            logger.error(f"LLM 生成答案失败: {e}")
            # 回退到原始答案
            return result.get("raw_answer")

    def _select_template(self, question: str) -> tuple[ThoughtTemplate | None, dict]:
        """选择模板并提取变量"""
        if self.use_llm and self.llm:
            return self._select_template_by_llm(question)
        else:
            return self._select_template_by_rule(question)

    def _select_template_by_rule(self, question: str) -> tuple[ThoughtTemplate | None, dict]:
        """基于规则匹配模板"""
        variables = {}

        # 直接根据问题模式匹配模板
        # 匹配司机姓名 + 班次查询
        match = re.match(r"(.+?)(今天)?排什么班", question)
        if match:
            variables["driverName"] = match.group(1)
            for t in self.registry.templates:
                if "班次" in t.template_name:
                    return t, variables

        # 匹配司机姓名 + 上班时间
        match = re.match(r"(.+?)(今天)?几点上班", question)
        if match:
            variables["driverName"] = match.group(1)
            for t in self.registry.templates:
                if "上班时间" in t.template_name:
                    return t, variables

        # 匹配司机姓名 + 下班时间
        match = re.match(r"(.+?)(今天)?几点下班", question)
        if match:
            variables["driverName"] = match.group(1)
            for t in self.registry.templates:
                if "下班时间" in t.template_name:
                    return t, variables

        # 匹配司机姓名 + 出勤状态
        match = re.match(r"(.+?)(今天)?有没有上班", question)
        if match:
            variables["driverName"] = match.group(1)
            for t in self.registry.templates:
                if "出勤" in t.template_name:
                    return t, variables

        # 匹配司机编码查询
        match = re.search(r"(.+?)的?(司机编码|编码|driverCode)是?什么", question)
        if match:
            variables["driverName"] = match.group(1)
            for t in self.registry.templates:
                if "编码" in t.template_name:
                    return t, variables

        # 回退：尝试从示例匹配
        return self._fallback_match(question)

    def _fallback_match(self, question: str) -> tuple[ThoughtTemplate | None, dict]:
        """回退匹配：任务块等特殊查询"""
        variables = {}

        # 任务块查询
        match = re.match(r"任务块(\d+)(分配给了?谁|从哪里到哪里|使用什么车|几点发车)", question)
        if match:
            variables["blockId"] = match.group(1)
            query_type = match.group(2)
            if "谁" in query_type or "分配" in query_type:
                for t in self.registry.templates:
                    if "任务块司机" in t.template_name:
                        return t, variables
            elif "哪里" in query_type or "到" in query_type:
                for t in self.registry.templates:
                    if "任务块线路" in t.template_name:
                        return t, variables

        # 无法匹配，返回 None
        return None, variables

    def _select_template_by_llm(self, question: str) -> tuple[ThoughtTemplate | None, dict]:
        """使用 LLM 选择模板"""
        template_list = self.registry.get_template_list_for_llm()

        system_prompt = """你是一个问题分类助手。根据用户问题，选择最合适的模板并提取变量。

注意事项：
1. 变量提取要准确：
   - driverCode 是司机的英文编码（如 gaobaolin1, zhangdongxu41）
   - driverName 是司机的中文姓名（如 高保林, 张东旭）
   - blockId 是任务块的数字ID
2. 如果问题中同时出现 driverCode 和 driverName，两个都要提取
3. 只返回 JSON，不要其他内容"""

        user_prompt = f"""用户问题: {question}

可用模板:
{json.dumps(template_list, ensure_ascii=False, indent=2)}

请返回 JSON 格式:
{{
    "template_id": "选中的模板ID",
    "variables": {{
        "driverCode": "司机英文编码（如有）",
        "driverName": "司机中文姓名（如有）",
        "blockId": "任务块ID（如有）"
    }}
}}"""

        response = self.llm.chat(system_prompt, user_prompt)
        try:
            # 提取 JSON
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                template = self.registry.get_template_by_id(result.get("template_id", ""))
                logger.info(f"LLM 选择模板: {template.template_id if template else 'None'}, 变量: {result.get('variables', {})}")
                return template, result.get("variables", {})
        except Exception as e:
            logger.error(f"LLM 响应解析失败: {e}")

        return None, {}

    def _execute_template(self, template: ThoughtTemplate, variables: dict) -> dict:
        """执行模板的查询步骤"""
        result = {
            "question": variables.get("_original_question", ""),
            "carrier_team": self.carrier_team,
            "date": self.date,
            "answer": None,
            "raw_answer": None,  # 原始字段值
            "entities": [],
            "query_steps": [],
            "data": None,
            "status": "success",  # success, not_found, error
        }

        current_data = None
        raw_answer = None

        for step in template.query_steps:
            step_result = self._execute_step(step, variables, current_data)
            result["query_steps"].append({
                "action": step.action,
                "description": step.description,
                "result": step_result.get("summary", ""),
            })

            if step_result.get("data"):
                current_data = step_result["data"]

            if step_result.get("entity"):
                result["entities"].append(step_result["entity"])

            # 记录查询状态
            if step.action == "query" and step_result.get("not_found"):
                result["status"] = "not_found"

            # 记录提取的答案
            if step.action == "extract" and step_result.get("answer") is not None:
                raw_answer = step_result["answer"]

        result["raw_answer"] = raw_answer
        result["data"] = current_data

        return result

    def _execute_step(self, step: QueryStep, variables: dict, current_data: dict | None) -> dict:
        """执行单个查询步骤"""
        result = {"data": None, "entity": None, "summary": "", "answer": None, "not_found": False}

        if step.action == "query":
            # 执行查询
            entity_type = step.entity_type
            field_name = step.field_name
            field_value = step.field_value

            # 替换变量
            if field_value and field_value.startswith("{") and field_value.endswith("}"):
                var_name = field_value[1:-1]
                field_value = variables.get(var_name, "")

            if entity_type == "driver":
                # 根据字段名查询司机
                if field_name == "driverName":
                    driver = self._find_driver_by_name(field_value)
                elif field_name == "driverCode":
                    driver = self._find_driver_by_code(field_value)
                else:
                    drivers = self.indexer.query("driver", field_name, field_value)
                    driver = drivers[0] if drivers else None

                if driver:
                    fields = driver.get("fields", {})
                    result["data"] = fields
                    result["entity"] = {"type": "driver", "name": fields.get("driverName"), "code": fields.get("driverCode")}
                    result["summary"] = f"找到司机: {fields.get('driverName')} ({fields.get('driverCode')})"
                else:
                    result["summary"] = f"未找到司机: {field_value}"
                    result["not_found"] = True

            elif entity_type == "task_block":
                if field_name == "id":
                    blocks = self.indexer.query("task_block", "id", field_value)
                elif field_name == "carrierDriverCode":
                    blocks = self.indexer.query("task_block", "carrierDriverCode", field_value)
                else:
                    blocks = self.indexer.query("task_block", field_name, field_value)

                if blocks:
                    result["data"] = [b.get("fields", {}) for b in blocks]
                    result["entity"] = {"type": "task_block", "count": len(blocks)}
                    result["summary"] = f"找到 {len(blocks)} 个任务块"
                else:
                    result["summary"] = f"未找到任务块: {field_value}"
                    result["not_found"] = True

            elif entity_type == "task":
                tasks = self.indexer.query("task", field_name, field_value)
                if tasks:
                    result["data"] = [t.get("fields", {}) for t in tasks]
                    result["entity"] = {"type": "task", "count": len(tasks)}
                    result["summary"] = f"找到 {len(tasks)} 个任务"
                else:
                    result["summary"] = f"未找到任务: {field_value}"
                    result["not_found"] = True

        elif step.action == "extract":
            # 提取字段
            if current_data:
                field_name = step.field_name
                value = self._get_field_value(current_data, field_name)
                result["data"] = current_data  # 保持原数据
                result["answer"] = value  # 记录答案
                result["summary"] = f"提取 {field_name} = {value}"

        return result

    def _find_driver_by_name(self, name: str) -> dict | None:
        """根据姓名查找司机"""
        drivers = self.indexer.query("driver")
        for d in drivers:
            if d.get("fields", {}).get("driverName") == name:
                return d
        return None

    def _find_driver_by_code(self, code: str) -> dict | None:
        """根据编码查找司机"""
        drivers = self.indexer.query("driver", "driverCode", code)
        return drivers[0] if drivers else None

    def _get_driver_mileage_ranking(self, driver_code: str) -> dict | None:
        """
        获取司机的累积里程排名信息

        Returns:
            {
                "driver_code": "gaobaolin1",
                "cumulative_mileage": 727.0,
                "rank": 6,
                "total_drivers": 29,
                "percentile": 20.7,  # 排名百分比（越低表示里程越少）
            }
        """
        # 获取所有司机的里程数据
        mileage_data = self.indexer.query("driver_mileage")
        if not mileage_data:
            return None

        # 按累积里程排序
        driver_mileages = []
        for m in mileage_data:
            fields = m.get("fields", {})
            code = fields.get("driverCode")
            mileage = fields.get("cumulativeMileage")
            if code and mileage is not None:
                driver_mileages.append({
                    "driver_code": code,
                    "cumulative_mileage": float(mileage),
                })

        # 按里程升序排序（里程少的排前面）
        driver_mileages.sort(key=lambda x: x["cumulative_mileage"])

        # 找到目标司机的排名
        total_drivers = len(driver_mileages)
        for rank, item in enumerate(driver_mileages, 1):
            if item["driver_code"] == driver_code:
                return {
                    "driver_code": driver_code,
                    "cumulative_mileage": item["cumulative_mileage"],
                    "rank": rank,
                    "total_drivers": total_drivers,
                    "percentile": round(rank / total_drivers * 100, 1),
                    "mileage_range": {
                        "min": driver_mileages[0]["cumulative_mileage"],
                        "max": driver_mileages[-1]["cumulative_mileage"],
                    },
                    # 所有司机里程列表（供分析）
                    "all_mileages": [x["cumulative_mileage"] for x in driver_mileages],
                }

        return None

    def _get_task_block_mileage(self, task_blocks: list[dict]) -> float:
        """计算任务块的总里程（从日志行中解析）"""
        total_mileage = 0.0
        for block in task_blocks:
            # 尝试从字段中获取里程
            mileage = block.get("mileage") or block.get("totalMileage")
            if mileage:
                try:
                    total_mileage += float(mileage)
                except (ValueError, TypeError):
                    pass
        return total_mileage if total_mileage > 0 else None

    def _get_driver_assignment_info(self, driver_code: str) -> dict | None:
        """
        获取司机的任务分配信息（包含本次分配里程）

        Returns:
            {
                "driver_code": "gaobaolin1",
                "task_count": 4,
                "cumulative_mileage": 1030.0,
                "assigned_mileage": 303.83,
                ...
            }
        """
        assignments = self.indexer.query("driver_assignment", "driverCode", driver_code)
        if assignments:
            fields = assignments[0].get("fields", {})
            return {
                "driver_code": fields.get("driverCode"),
                "task_count": fields.get("taskCount"),
                "cumulative_mileage": fields.get("cumulativeMileage"),
                "work_days": fields.get("workDays"),
                "daily_avg_mileage": fields.get("dailyAvgMileage"),
                "assigned_mileage": fields.get("assignedMileage"),
            }
        return None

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


def run_single_query(engine: LogQueryEngine, question: str) -> None:
    """执行单次查询"""
    print(f"\n{'='*60}")
    print(f"车队: {engine.carrier_team}  日期: {engine.date}")
    print(f"问题: {question}")
    print(f"{'='*60}\n")

    result = engine.query(question)

    if result.get("error"):
        if result.get("badcase_recorded"):
            print(f"无法匹配模板")
            print(f"问题已记录，系统将在后台尝试学习新模板...")
        else:
            print(f"错误: {result['error']}")
        return

    print(f"匹配模板: {result.get('template', '未知')}")
    print(f"\n答案: {result.get('answer', '无结果')}")

    if result.get("query_steps"):
        print(f"\n查询步骤:")
        for i, step in enumerate(result["query_steps"], 1):
            print(f"  {i}. {step['description']}")

    if result.get("entities"):
        print(f"\n相关实体:")
        for e in result["entities"]:
            print(f"  - {e}")


def run_interactive(engine: LogQueryEngine) -> None:
    """交互模式"""
    print(f"\n=== 日志查询 (交互模式) ===")
    print(f"车队: {engine.carrier_team}  日期: {engine.date}")
    print("输入问题，输入 q 退出\n")

    while True:
        try:
            question = input("问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出。")
            break

        if not question or question.lower() in ("q", "quit", "exit"):
            print("退出。")
            break

        run_single_query(engine, question)
        print()


def main():
    parser = argparse.ArgumentParser(description="日志数据查询 (模板驱动)")
    parser.add_argument(
        "--carrier-team", "-t", type=str, required=True,
        help="车队编码 (如 010L052)"
    )
    parser.add_argument(
        "--date", "-d", type=str, required=True,
        help="日期 YYYY-MM-DD"
    )
    parser.add_argument(
        "--question", "-q", type=str, default=None,
        help="查询问题"
    )
    parser.add_argument(
        "--interactive", "-i", action="store_true",
        help="交互模式"
    )
    parser.add_argument(
        "--use-llm", action="store_true",
        help="使用 LLM 进行模板选择"
    )
    parser.add_argument(
        "--no-badcase-process", action="store_true",
        help="禁用 badcase 自动处理"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="详细日志"
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    engine = LogQueryEngine(
        args.carrier_team, args.date,
        use_llm=args.use_llm,
        badcase_auto_process=not args.no_badcase_process
    )

    if args.interactive:
        run_interactive(engine)
    elif args.question:
        run_single_query(engine, args.question)
    else:
        print("请提供 --question 或使用 --interactive 模式")
        print(f"示例: python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 -q '张士成今天排什么班？'")
        print(f"      python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 -i")


if __name__ == "__main__":
    main()
