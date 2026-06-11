"""
日志数据查询入口 — 新架构（原子工具 + 思维模板）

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
from total_qa.tools import ToolExecutor, ToolRegistry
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
        # 先加载旧格式模板（兼容）
        for filename in ["single_step_templates.json", "multi_step_templates.json"]:
            filepath = os.path.join(self.template_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for t in data:
                        self.templates.append(ThoughtTemplate.from_dict(t))

        # 加载新格式模板（优先）
        v2_filepath = os.path.join(self.template_dir, "v2_tool_based_templates.json")
        if os.path.exists(v2_filepath):
            with open(v2_filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                for t in data:
                    template = ThoughtTemplate.from_dict(t)
                    # 新格式模板放在前面（优先匹配）
                    self.templates.insert(0, template)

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
    """
    日志查询引擎 — 新架构

    架构:
    1. 原子工具层: 独立的数据操作单元（ToolRegistry）
    2. 思维模板层: 描述推理模式，引用工具（TemplateRegistry）
    3. 执行引擎: 协调模板和工具执行（ToolExecutor）
    """

    def __init__(self, carrier_team: str, date: str, use_llm: bool = False, badcase_auto_process: bool = True):
        self.carrier_team = carrier_team
        self.date = date
        self.log_path = f"total_qa/data/logs/{carrier_team}/{date}.log"
        self.indexer = LogIndexer()
        self.registry = TemplateRegistry()
        self._loaded = False

        # 工具执行器
        self.tool_executor: ToolExecutor | None = None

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

        # 初始化工具执行器
        self.tool_executor = ToolExecutor(self.indexer)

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

        # 1. 选择模板（支持多选）
        templates, variables = self._select_template(question)
        if not templates:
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

        # 2. 执行所有模板（共享变量和结果）
        all_results = []
        merged_result = {
            "success": True,
            "data": {},
            "raw_answer": None,
            "query_steps": [],
            "entities": [],
            "variables": variables,
            "tool_results": {},
            "templates": [],
            "template_ids": [],
        }

        for template in templates:
            logger.info(f"执行模板: {template.template_id}")

            if template.uses_new_format():
                result = self.tool_executor.execute_template(template, variables.copy(), original_question, self.date)
            else:
                result = self._execute_template_legacy(template, variables)

            # 合并结果
            merged_result["templates"].append(template.template_name)
            merged_result["template_ids"].append(template.template_id)
            merged_result["query_steps"].extend(result.get("query_steps", []))
            merged_result["entities"].extend(result.get("entities", []))
            merged_result["tool_results"].update(result.get("tool_results", {}))

            # 合并数据（以模板 ID 为 key）
            if result.get("data"):
                merged_result["data"][template.template_id] = result["data"]

            # 更新变量（后续模板可使用）
            if result.get("variables"):
                variables.update(result["variables"])

            # 记录每个模板的结果
            all_results.append({
                "template_id": template.template_id,
                "template_name": template.template_name,
                "success": result.get("success", False),
                "data": result.get("data"),
                "raw_answer": result.get("raw_answer"),
            })

            if not result.get("success"):
                merged_result["success"] = False

        merged_result["question"] = original_question
        merged_result["all_template_results"] = all_results

        # 3. 使用 LLM 组织自然语言答案
        if self.llm:
            merged_result["answer"] = self._generate_answer_multi_template(original_question, merged_result)
        else:
            # 没有 LLM 时，使用所有 raw_answer 拼接
            raw_answers = [r.get("raw_answer") for r in all_results if r.get("raw_answer")]
            merged_result["answer"] = "; ".join(str(a) for a in raw_answers) if raw_answers else None

        return merged_result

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
"为什么给 gaobaolin1 分发了亳州利辛站的任务？" -> "查询司机 gaobaolin1 的任务分配情况" """

        user_prompt = f"用户问题：{question}\n\n标准问题："

        try:
            rewritten = self.llm.chat(system_prompt, user_prompt)
            rewritten = rewritten.strip().strip('"').strip('。')
            return rewritten if rewritten else question
        except Exception as e:
            logger.error(f"问题改写失败: {e}")
            return question

    def _generate_answer(self, question: str, result: dict) -> str:
        """使用 LLM 生成自然语言答案"""
        context_parts = []

        # 查询步骤
        if result.get("query_steps"):
            context_parts.append("查询步骤:")
            for i, step in enumerate(result["query_steps"], 1):
                summary = step.get("summary", step.get("result", ""))
                context_parts.append(f"  {i}. {step.get('description', step.get('tool_id', ''))}: {summary}")

        # 收集的数据
        data_context = ""
        if result.get("data"):
            data = result["data"]
            if isinstance(data, list):
                context_parts.append(f"\n查询到的数据: {len(data)} 条记录")
                data_items = []
                for i, item in enumerate(data[:10]):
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

                assignment = self._get_driver_assignment_info(driver_code)
                if assignment:
                    pre_assign_mileage = assignment['cumulative_mileage'] - assignment['assigned_mileage'] if assignment['cumulative_mileage'] and assignment['assigned_mileage'] else None
                    pre_assign_str = f"{pre_assign_mileage:.1f} km（估算）" if pre_assign_mileage is not None else "未知"
                    assignment_context = f"""
【本次任务分配信息】
- 任务数量: {assignment['task_count']} 个
- 本次分配任务总里程: {assignment['assigned_mileage']} km
- 分配前累积里程: {pre_assign_str}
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
            return result.get("raw_answer")

    def _generate_answer_multi_template(self, question: str, result: dict) -> str:
        """使用 LLM 生成多模板综合答案"""
        context_parts = []

        # 模板执行信息
        context_parts.append(f"执行了 {len(result.get('templates', []))} 个模板:")
        for i, tname in enumerate(result.get("templates", []), 1):
            context_parts.append(f"  {i}. {tname}")

        # 各模板查询步骤
        if result.get("query_steps"):
            context_parts.append("\n查询步骤:")
            for i, step in enumerate(result["query_steps"], 1):
                summary = step.get("summary", step.get("result", ""))
                context_parts.append(f"  {i}. {step.get('description', step.get('tool_id', ''))}: {summary}")

        # 各模板数据
        for template_id, data in result.get("data", {}).items():
            context_parts.append(f"\n【{template_id} 数据】")
            if isinstance(data, list):
                context_parts.append(f"查询到 {len(data)} 条记录")
                for i, item in enumerate(data[:5]):
                    item_str = json.dumps(item, ensure_ascii=False)
                    context_parts.append(f"  {i+1}. {item_str[:300]}")
            elif isinstance(data, dict):
                # 简化显示关键字段
                key_fields = ["driverCode", "driverName", "groupName", "scheduleDate", "attendanceStatus",
                              "rank", "total_drivers", "cumulative_mileage", "task_count", "assigned_mileage",
                              "is_rest", "group_name"]
                for k in key_fields:
                    if k in data:
                        context_parts.append(f"  - {k}: {data[k]}")

        # 实体信息
        if result.get("entities"):
            context_parts.append("\n相关实体:")
            for e in result["entities"]:
                if isinstance(e, dict) and "type" in e:
                    context_parts.append(f"  - 类型: {e.get('type')}")
                    if e.get("data"):
                        edata = e["data"]
                        if isinstance(edata, dict):
                            context_parts.append(f"    关键信息: {json.dumps({k:v for k,v in edata.items() if k in ['driverCode', 'driverName', 'rank', 'cumulative_mileage', 'is_rest', 'group_name']}, ensure_ascii=False)}")

        # 添加里程排名解释
        ranking_entity = None
        for e in result.get("entities", []):
            if isinstance(e, dict) and e.get("type") == "ranking":
                ranking_entity = e.get("data")
                break

        if ranking_entity:
            rank = ranking_entity.get("rank", 0)
            total = ranking_entity.get("total_drivers", 0)
            mileage = ranking_entity.get("cumulative_mileage", 0)
            min_mileage = ranking_entity.get("mileage_range", {}).get("min", 0)
            max_mileage = ranking_entity.get("mileage_range", {}).get("max", 0)

            ranking_explanation = f"""
【里程排名说明】
- 排名规则：按累计里程升序排列，第1名里程最少（{min_mileage} km），第{total}名里程最多（{max_mileage} km）
- 当前司机排名：第 {rank} 名 / 共 {total} 名司机，累计里程 {mileage} km
- 排名含义：排名越靠前（数字越小），累计里程越少，在里程均衡策略下越容易被分配新任务
"""
            context_parts.append(ranking_explanation)

        context = "\n".join(context_parts) if context_parts else "未查询到数据"

        # 检索算法文档
        doc_context = ""
        if "为什么" in question or "原因" in question or "分析" in question:
            from total_qa.docs_retriever import DocsRetriever
            retriever = DocsRetriever()
            doc_context = retriever.retrieve(question)

        system_prompt = """你是一个数据分析助手。用户问题触发了多个查询模板，你需要综合所有查询结果来回答问题。

重要规则：
1. **综合数据**：整合所有模板的查询结果，形成完整的数据图景
2. **先展示后分析**：先客观展示关键数据，再进行分析
3. **回答针对性**：针对用户的原始问题回答，不要泛泛而谈
4. **引用算法**：如有算法文档，引用相关规则解释

回答格式：
【数据摘要】
- 列出关键数据点

【分析回答】
- 针对问题的具体分析"""

        user_prompt = f"""用户问题: {question}

查询结果:
{context}
"""
        if doc_context:
            user_prompt += f"""
相关算法知识:
{doc_context}
"""

        user_prompt += "\n请综合以上信息回答用户问题:"

        try:
            answer = self.llm.chat(system_prompt, user_prompt)
            return answer
        except Exception as e:
            logger.error(f"LLM 生成答案失败: {e}")
            return str(result.get("data"))

    def _select_template(self, question: str) -> tuple[list[ThoughtTemplate] | None, dict]:
        """选择模板并提取变量，返回模板列表"""
        if self.use_llm and self.llm:
            return self._select_template_by_llm(question)
        else:
            # 规则匹配返回单个模板的列表
            template, variables = self._select_template_by_rule(question)
            if template:
                return [template], variables
            return None, variables

    def _select_template_by_rule(self, question: str) -> tuple[ThoughtTemplate | None, dict]:
        """基于规则匹配模板"""
        variables = {}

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

        return None, variables

    def _select_template_by_llm(self, question: str) -> tuple[ThoughtTemplate | None, dict]:
        """使用 LLM 选择模板"""
        template_list = self.registry.get_template_list_for_llm()

        system_prompt = """你是一个问题分类助手。根据用户问题，选择所有相关的模板并提取变量。

注意事项：
1. **多选模板**：可以选择多个相关模板，按相关性排序。系统会依次执行所有模板并共享查询结果。
2. **变量提取规则**：
   - driver: 司机的中文姓名或英文编码（如 高保林、gaobaolin1）
   - blockId: 任务块的数字ID
   - 如果问题中有司机相关信息，统一放到 driver 字段
3. 只返回 JSON，不要其他内容"""

        user_prompt = f"""用户问题: {question}

可用模板:
{json.dumps(template_list, ensure_ascii=False, indent=2)}

请返回 JSON 格式:
{{
    "template_ids": ["模板ID1", "模板ID2", ...],
    "variables": {{
        "driver": "司机姓名或编码（如有）",
        "blockId": "任务块ID（如有）"
    }}
}}"""

        response = self.llm.chat(system_prompt, user_prompt)
        try:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                template_ids = result.get("template_ids", [])
                # 兼容旧格式（单个 template_id）
                if not template_ids and result.get("template_id"):
                    template_ids = [result.get("template_id")]

                templates = []
                for tid in template_ids:
                    t = self.registry.get_template_by_id(tid)
                    if t:
                        templates.append(t)

                if templates:
                    # 兼容旧变量名：把 driverCode 或 driverName 映射到 driver
                    variables = result.get("variables", {})
                    if "driver" not in variables:
                        if variables.get("driverCode"):
                            variables["driver"] = variables["driverCode"]
                        elif variables.get("driverName"):
                            variables["driver"] = variables["driverName"]

                    logger.info(f"LLM 选择模板: {[t.template_id for t in templates]}, 变量: {variables}")
                    return templates, variables
        except Exception as e:
            logger.error(f"LLM 响应解析失败: {e}")

        return None, {}

    def _execute_template_legacy(self, template: ThoughtTemplate, variables: dict) -> dict:
        """执行模板的查询步骤（旧格式兼容）"""
        result = {
            "question": variables.get("_original_question", ""),
            "carrier_team": self.carrier_team,
            "date": self.date,
            "answer": None,
            "raw_answer": None,
            "entities": [],
            "query_steps": [],
            "data": None,
            "status": "success",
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

            if step.action == "query" and step_result.get("not_found"):
                result["status"] = "not_found"

            if step.action == "extract" and step_result.get("answer") is not None:
                raw_answer = step_result["answer"]

        result["raw_answer"] = raw_answer
        result["data"] = current_data

        return result

    def _execute_step(self, step: QueryStep, variables: dict, current_data: dict | None) -> dict:
        """执行单个查询步骤（旧格式兼容）"""
        result = {"data": None, "entity": None, "summary": "", "answer": None, "not_found": False}

        if step.action == "query":
            entity_type = step.entity_type
            field_name = step.field_name
            field_value = step.field_value

            if field_value and field_value.startswith("{") and field_value.endswith("}"):
                var_name = field_value[1:-1]
                field_value = variables.get(var_name, "")

            if entity_type == "driver":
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
            if current_data:
                field_name = step.field_name
                value = self._get_field_value(current_data, field_name)
                result["data"] = current_data
                result["answer"] = value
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
        """获取司机的累积里程排名信息"""
        mileage_data = self.indexer.query("driver_mileage")
        if not mileage_data:
            return None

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

        driver_mileages.sort(key=lambda x: x["cumulative_mileage"])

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
                    "all_mileages": [x["cumulative_mileage"] for x in driver_mileages],
                }

        return None

    def _get_task_block_mileage(self, task_blocks: list[dict]) -> float:
        """计算任务块的总里程"""
        total_mileage = 0.0
        for block in task_blocks:
            mileage = block.get("mileage") or block.get("totalMileage")
            if mileage:
                try:
                    total_mileage += float(mileage)
                except (ValueError, TypeError):
                    pass
        return total_mileage if total_mileage > 0 else None

    def _get_driver_assignment_info(self, driver_code: str) -> dict | None:
        """获取司机的任务分配信息"""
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

    def _get_field_value(self, data: dict, path: str) -> any:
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
            print(f"  {i}. {step.get('description', step.get('tool_id', ''))}")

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
