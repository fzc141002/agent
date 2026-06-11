# TotalRAG 项目介绍

> Thought Template Augmented Long-Context Language Models

## 1. 项目概述

**TotalRAG** 是基于论文 **TOTAL (Thought Template Augmented LCLMs)** 的实现项目。项目的核心思想是使用**思维模板 (Thought Template)** 作为可复用的推理缓存，将"如何思考"与"知道什么"分离，引导长上下文语言模型进行结构化多跳推理。

### 核心理念

传统 RAG 系统侧重于"检索什么"，而 TOTAL 框架强调"如何思考"。通过将推理模式抽象为可复用的模板，系统可以：

- **复用推理模式**：相似问题共享同一套推理逻辑
- **降低推理成本**：模板作为推理缓存，减少重复计算
- **提升可解释性**：每个推理步骤都有明确的工具调用链
- **支持持续进化**：模板可根据错误案例自动优化

### 核心公式

```
â = LCLM(q, T, D_large)
```

推理时同时输入查询 `q`、模板集 `T` 和大规模文档集 `D_large`，模型根据模板引导进行结构化推理。

---

## 2. 系统架构

### 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                         用户查询 (q)                              │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      查询规划器 (QueryPlanner)                    │
│                    选择相关子模板序列                               │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      执行引擎 (Execution Engine)                   │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐          │
│  │  模板层      │ →  │  工具层      │ →  │  数据层      │          │
│  │  Templates  │    │  MetaTools  │    │  LogIndexer │          │
│  └─────────────┘    └─────────────┘    └─────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      上下文黑板 (ContextBlackboard)                │
│                      变量传递与状态管理                             │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      答案 + 推理链路                               │
└─────────────────────────────────────────────────────────────────┘
```

### 三层架构设计

| 层级 | 组件 | 职责 |
|------|------|------|
| **模板层** | ThoughtTemplate | 定义推理模式、工具调用序列、输入输出变量 |
| **工具层** | MetaTools | 原子操作单元，执行具体查询、聚合、提取等操作 |
| **数据层** | LogIndexer | 日志解析、实体索引、文档检索 |

---

## 3. 目录结构

```
TotalRAG/
├── total_qa/                          # 核心模块
│   ├── config.py                      # 全局配置
│   ├── llm_client.py                  # LLM 客户端封装
│   ├── pipeline.py                    # 阶段1+2 完整流水线
│   ├── main.py                        # 主入口
│   ├── query.py                       # 交互式查询规划入口
│   ├── unified_query.py               # 统一查询入口
│   │
│   ├── models/                        # 核心数据模型
│   │   ├── template.py                # ThoughtTemplate, ToolCall, QueryStep
│   │   ├── document.py                # Document, DocumentChunk, PartitionInfo
│   │   └── query_trace.py             # QueryTrace, TraceStep, HumanChain
│   │
│   ├── tools/                         # 原子工具层
│   │   ├── meta_tools.py              # MetaTool 基类 + 13个具体工具实现
│   │   └── executor.py                # ToolExecutor 工具执行器
│   │
│   ├── template_evolution/            # 模板进化模块
│   │   ├── evolver.py                 # TemplateEvolver 模板进化器
│   │   ├── operations.py              # 增量操作定义
│   │   ├── applier.py                 # 操作应用器
│   │   └── validator.py               # 三重验证器
│   │
│   ├── template_updater/              # 模板迭代更新
│   │   ├── scorer.py                  # TemplateScorer 模板评分
│   │   ├── feedback.py                # TextGradientFeedback 文本梯度反馈
│   │   └── updater.py                 # TemplateUpdater 更新执行
│   │
│   ├── log_processor/                 # 日志处理模块
│   │   ├── parser.py                  # LogParser 日志解析器
│   │   ├── indexer.py                 # LogIndexer 实体索引器
│   │   └── entity_types.py            # 实体类型定义
│   │
│   ├── log_fetcher/                   # 日志获取模块
│   │   └── chrome_cookie.py           # DongMonitor 日志获取
│   │
│   ├── indexer/                       # 文本分区索引
│   │   ├── partition.py               # PartitionIndexer
│   │   └── retriever.py               # Retriever
│   │
│   ├── engine/                        # 执行引擎
│   │   ├── blackboard.py              # ContextBlackboard 上下文黑板
│   │   ├── query_planner.py           # QueryPlanner 查询规划器
│   │   └── log_query_engine.py        # 日志查询引擎
│   │
│   ├── question_generator/            # 问题生成器
│   │   └── advanced_generator.py
│   │
│   ├── data/                          # 数据目录
│   │   ├── logs/                      # 原始日志 (按车队分目录)
│   │   ├── index/                     # 日志索引
│   │   ├── templates/                 # 模板文件
│   │   ├── docs/                      # 算法设计文档
│   │   ├── badcase/                   # 错误案例
│   │   └── output/                    # 输出结果
│   │
│   └── scripts/                       # 脚本工具
│       └── badcase_handler.py
│
├── cli-anything-monitor/              # CLI 监控工具子项目
│
├── run_evolution.py                   # 模板进化入口脚本
├── run_batch_evolution.py             # 批量进化脚本
├── run_async_evolution.py             # 异步进化脚本
├── run_real_evolution.py              # 真实进化脚本
├── run_evolution_with_manual_questions.py
├── test.py                            # 测试文件
│
├── evolution_config.json              # 进化配置
├── requirements.txt                   # 依赖
├── .env                               # 环境变量配置
│
├── 设计思路.md                        # 系统设计思路文档
├── 逻辑.md                            # TOTAL 论文实现逻辑
├── 任务进度.md                        # 项目进度跟踪
└── 关键字查询.md                      # 关键字查询说明
```

---

## 4. 核心模块详解

### 4.1 数据模型 (`models/`)

#### ThoughtTemplate (思维模板)

```python
@dataclass
class ThoughtTemplate:
    template_id: str              # 唯一标识
    template_name: str            # 模板名称 (LLM 选择依据)
    description: str              # 模板描述
    thought_pattern: str          # 思维模式 (场景、推理步骤、数据需求)
    tool_calls: List[ToolCall]    # 工具调用序列 (核心)
    input_vars: List[str]         # 输入变量
    output_var: str               # 输出字段
    examples: List[str]           # 示例问题列表
    score: float                  # 模板评分
    hit_count: int                # 命中次数
    miss_count: int               # 失败次数
```

#### ToolCall (工具调用)

```python
@dataclass
class ToolCall:
    tool_id: str                  # 引用原子工具
    params: Dict[str, Any]        # 参数映射 (支持变量占位符 ${var})
    save_as: str                  # 结果保存变量名
    condition: Optional[str]      # 条件执行支持
```

#### 支持的变量占位符

- `${entity_name}` - 从上下文黑板获取变量值
- `${input.entity_name}` - 从输入参数获取值

### 4.2 原子工具层 (`tools/`)

#### MetaTool 基类

```python
class MetaTool(ABC):
    tool_id: str                  # 工具唯一标识
    name: str                     # 工具名称
    description: str              # 工具描述
    category: ToolCategory        # 工具类别 (QUERY/AGGREGATE/EXTRACT)
    parameters: List[ToolParam]   # 参数定义

    @abstractmethod
    def execute(self, params: Dict, context: Dict) -> Any:
        """执行工具并返回结果"""
        pass
```

#### 已实现的 13 个工具

| 工具ID | 名称 | 类别 | 功能描述 |
|--------|------|------|----------|
| `query_driver` | 司机查询 | QUERY | 根据姓名或编码查询司机信息 |
| `query_driver_by_name` | 姓名查司机 | QUERY | 根据姓名查询司机信息 |
| `query_driver_by_code` | 编码查司机 | QUERY | 根据编码查询司机信息 |
| `get_driver_schedule` | 司机排班 | QUERY | 获取司机排班状态 (上班/休息) |
| `query_task_blocks_by_driver` | 司机任务块 | QUERY | 查询司机的所有任务块 |
| `query_task_block_by_id` | 任务块详情 | QUERY | 根据ID查询任务块详情 |
| `query_task_by_proposal_code` | 任务编码查询 | QUERY | 根据任务编码查询任务 |
| `query_tasks_by_driver` | 司机任务 | QUERY | 查询司机的所有任务 |
| `list_all_drivers` | 司机列表 | QUERY | 列出所有司机排班信息 |
| `get_mileage_ranking` | 里程排名 | AGGREGATE | 获取司机里程排名 |
| `get_driver_assignment` | 任务分配 | QUERY | 获取任务分配信息 |
| `extract_field` | 字段提取 | EXTRACT | 从记录中提取指定字段值 |
| `count_records` | 记录统计 | AGGREGATE | 统计记录数量 |

### 4.3 模板进化系统 (`template_evolution/`)

#### 进化流程

```
失败案例记录 → 错误原因分析 → 增量操作生成 → 操作应用 → 三重验证 → 保存/回滚
```

#### 增量操作类型

```python
class OperationType(Enum):
    MODIFY_TOOL_PARAM = "modify_tool_param"   # 修改工具参数
    ADD_TOOL = "add_tool"                     # 添加工具调用
    REMOVE_TOOL = "remove_tool"               # 移除工具调用
    ADD_CONDITION = "add_condition"           # 添加条件分支
    REORDER_TOOLS = "reorder_tools"           # 重排序工具
```

#### 三重验证机制

1. **结构验证**：检查模板结构完整性、工具引用有效性
2. **执行验证**：模拟执行工具调用序列，确保无运行时错误
3. **语义验证**：LLM 评估修改后的模板是否能解决问题

### 4.4 模板迭代更新 (`template_updater/`)

#### 评分机制

```
F(t_i) = Σ f_i(q_train)
```

统计模板的 `hit_count` 和 `miss_count`，计算综合评分。

#### 文本梯度反馈

区分错误类型：
- **RETRIEVAL_ERROR**：检索失败，未能获取所需数据
- **REASONING_ERROR**：推理失败，数据正确但结论错误

生成决策：
- **KEEP**：保持模板不变
- **FIX**：修订模板
- **ADD**：新增变体模板
- **DISCARD**：丢弃模板

### 4.5 日志处理 (`log_processor/`)

#### 实体类型

支持识别以下实体类型：

| 实体类型 | 说明 | 关键字段 |
|----------|------|----------|
| `driver` | 司机 | driverCode, driverName, scheduleStatus |
| `task_block` | 任务块 | taskBlockId, driverCode, startTime, endTime |
| `task` | 任务 | taskId, proposalCode, taskType |
| `resource` | 资源 | resourceId, resourceType |
| `vehicle` | 车辆 | vehicleId, vehicleType |

#### 索引结构

```python
# 按 ID 精确查询
entity_index[entity_id] → Entity

# 按字段值查询
field_index[field_name][field_value] → List[Entity]

# 复合键查询 (entity_id + scheduleDate)
composite_index[(entity_id, scheduleDate)] → Entity
```

---

## 5. 工作流程

### 阶段 1: 冷启动模板构建

```
┌─────────────────────────────────────────────────────────────────┐
│                    人工链路 (5-10条)                              │
│                  记录问题 → 推理步骤 → 答案                        │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      种子模板生成                                 │
│                  从人工链路提取推理模式                             │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      文本分区索引构建                              │
│                  PartitionIndexer 分区索引                        │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Agent 自动探索                               │
│                生成问题 → 尝试回答 → 失败分析 → 新模板              │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      合并去重                                     │
│                  生成初始模板池 T_init                             │
└─────────────────────────────────────────────────────────────────┘
```

### 阶段 2: 模板迭代更新

```
┌─────────────────────────────────────────────────────────────────┐
│                      评估模板性能                                 │
│                  计算 F(t_i) 评分                                 │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      识别低效模板                                 │
│                  score < τ 的模板需要优化                          │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      文本梯度反馈                                 │
│                  分析错误原因 (检索/推理)                          │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      决策执行                                     │
│           KEEP / FIX / ADD / DISCARD                             │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      迭代 2-3 轮                                  │
│                  直到模板池稳定                                    │
└─────────────────────────────────────────────────────────────────┘
```

### 阶段 3: 推理

```
┌─────────────────────────────────────────────────────────────────┐
│                      接收新问题 q                                 │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      LLM 选择模板                                 │
│                  根据问题匹配 template_name                        │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      逐步执行工具调用                              │
│           tool_1 → tool_2 → ... → tool_n                        │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      上下文黑板变量传递                            │
│           ${var} 在工具间传递中间结果                              │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      输出答案 + 推理链路                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## 6. 配置说明

### 环境变量 (`.env`)

```bash
# LLM 配置
TOTAL_QA_MODEL=GLM-5
TOTAL_QA_BASE_URL=http://ai-api.jdcloud.com/v1
TOTAL_QA_API_KEY=pk-xxx

# 可选配置
TOTAL_QA_TEMPERATURE=0.7
```

### 进化配置 (`evolution_config.json`)

```json
{
  "question": "为什么没有给 liguang185 安排任务",
  "answer": "该司机在司机排班中是休息",
  "log_file": "/path/to/log",
  "partition_name": "driver_schedule",
  "max_iterations": 5
}
```

### 全局配置 (`config.py`)

```python
@dataclass
class LLMConfig:
    model_name: str = "GLM-5"
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.7

@dataclass
class IndexerConfig:
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    embedding_model: str = "text-embedding-ada-002"

@dataclass
class TemplateConfig:
    score_threshold: float = 0.6
    max_update_iterations: int = 3

@dataclass
class AgentExplorerConfig:
    max_exploration_rounds: int = 10
```

---

## 7. 模板示例

### 司机排班查询模板

```json
{
  "template_id": "TPL_v2_001",
  "template_name": "司机班次查询",
  "description": "查询指定司机的排班信息，包括工作状态、班次时间等",
  "thought_pattern": "当用户询问某司机的排班、上班状态、是否工作等问题时使用",
  "tool_calls": [
    {
      "tool_id": "query_driver",
      "params": {
        "driver_identifier": "${input.driver_name}"
      },
      "save_as": "driver_info"
    },
    {
      "tool_id": "get_driver_schedule",
      "params": {
        "driver_code": "${driver_info.driverCode}"
      },
      "save_as": "schedule_info"
    }
  ],
  "input_vars": ["driver_name"],
  "output_var": "schedule_info",
  "examples": [
    "张三今天上班吗",
    "李四的排班是什么",
    "王五这周休息吗"
  ]
}
```

### 任务分配分析模板

```json
{
  "template_id": "TPL_v2_003",
  "template_name": "司机任务分配分析",
  "description": "分析为什么给某司机分配了特定任务",
  "thought_pattern": "当用户询问任务分配原因、为什么某司机有/没有任务时使用",
  "tool_calls": [
    {
      "tool_id": "query_driver",
      "params": {
        "driver_identifier": "${input.driver_name}"
      },
      "save_as": "driver_info"
    },
    {
      "tool_id": "get_driver_schedule",
      "params": {
        "driver_code": "${driver_info.driverCode}"
      },
      "save_as": "schedule_status"
    },
    {
      "tool_id": "query_task_blocks_by_driver",
      "params": {
        "driver_code": "${driver_info.driverCode}"
      },
      "save_as": "task_blocks",
      "condition": "${schedule_status} == '上班'"
    }
  ],
  "input_vars": ["driver_name"],
  "output_var": "analysis_result",
  "examples": [
    "为什么没有给张三安排任务",
    "李四今天为什么有这么多任务"
  ]
}
```

### 已实现的模板列表

| 模板ID | 名称 | 功能描述 |
|--------|------|----------|
| TPL_v2_001 | 司机班次查询 | 查询司机排班信息 |
| TPL_v2_002 | 司机任务块查询 | 查询任务块详情 |
| TPL_v2_003 | 司机任务分配分析 | 分析任务分配原因 |
| TPL_v2_004 | 任务块详情查询 | 根据ID查任务块 |
| TPL_v2_005 | 司机任务数量统计 | 统计任务数量 |
| TPL_v2_006 | 司机上班时间查询 | 查询上班时间 |
| TPL_v2_007 | 司机下班时间查询 | 查询下班时间 |
| TPL_v2_008 | 司机出勤状态查询 | 查询出勤状态 |
| TPL_v2_009 | 司机编码查询 | 姓名查编码 |
| TPL_v2_010 | 任务司机查询 | 任务查司机 |
| TPL_v2_011 | 车队司机排班统计 | 批量排班查询 |

---

## 8. 命令行工具

### 8.1 安装依赖

```bash
pip install -r requirements.txt
```

### 8.2 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入 LLM API 配置
```

环境变量说明：

```bash
# 必需配置
TOTAL_QA_MODEL=GLM-5                    # LLM 模型名称
TOTAL_QA_BASE_URL=http://ai-api.jdcloud.com/v1  # API 地址
TOTAL_QA_API_KEY=pk-xxx                 # API Key

# 可选配置
TOTAL_QA_TEMPERATURE=0.7                # 生成温度
```

---

### 8.3 日志查询命令 (推荐)

**主要查询入口** - 支持模板匹配、工具执行、LLM 增强：

```bash
# 单次查询 (必需参数: 车队、日期、问题)
python -m total_qa.scripts.log_query \
    --carrier-team 010L052 \
    --date 2026-05-28 \
    --question "张士成今天排什么班？"

# 简写形式
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 -q "张士成今天排什么班？"

# 交互模式 (反复输入问题)
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 --interactive

# 启用 LLM (智能模板选择 + 自然语言答案生成)
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 -q "为什么没有给高保林安排任务？" --use-llm

# 禁用 badcase 自动处理
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 -q "..." --no-badcase-process

# 详细日志
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 -q "..." --verbose
```

**参数说明：**

| 参数 | 简写 | 必需 | 说明 |
|------|------|------|------|
| `--carrier-team` | `-t` | 是 | 车队编码 (如 010L052) |
| `--date` | `-d` | 是 | 日期，格式 YYYY-MM-DD |
| `--question` | `-q` | 否 | 查询问题 (不提供则需用 -i) |
| `--interactive` | `-i` | 否 | 交互模式 |
| `--use-llm` | | 否 | 使用 LLM 进行模板选择和答案生成 |
| `--no-badcase-process` | | 否 | 禁用 badcase 自动处理 |
| `--verbose` | `-v` | 否 | 详细日志 |

**支持的问题类型：**

| 问题类型 | 示例 | 匹配模板 |
|----------|------|----------|
| 班次查询 | "张士成今天排什么班？" | 司机班次查询 |
| 上班时间 | "李四今天几点上班？" | 司机上班时间查询 |
| 下班时间 | "王五今天几点下班？" | 司机下班时间查询 |
| 出勤状态 | "张三今天有没有上班？" | 司机出勤状态查询 |
| 休息状态 | "李四今天是不是休息？" | 司机出勤状态查询 |
| 编码查询 | "高保林的司机编码是什么？" | 司机编码查询 |
| 任务分配 | "为什么没有给 gaobaolin1 安排任务？" | 司机任务分配分析 |
| 休息司机 | "今天有哪些司机休息？" | 车队司机排班统计 |
| 在岗司机 | "今天在岗的司机有哪些？" | 车队司机排班统计 |

---

### 8.4 统一查询命令

**整合日志获取 + 模板查询** - 自动从 DongMonitor 获取日志：

```bash
# 单次查询 (自动获取日志)
python -m total_qa.unified_query \
    --carrier-team 010L052 \
    --date 2026-05-28 \
    --question "张士成今天排什么班？"

# 交互模式
python -m total_qa.unified_query -t 010L052 -d 2026-05-28 --interactive

# 强制刷新日志 (重新从 DongMonitor 获取)
python -m total_qa.unified_query -t 010L052 -d 2026-05-28 -q "..." --refresh-logs

# 启用 LLM
python -m total_qa.unified_query -t 010L052 -d 2026-05-28 -q "..." --use-llm

# 指定 DongMonitor 系统和应用
python -m total_qa.unified_query -t 010L052 -d 2026-05-28 -q "..." \
    --system vrp-brain \
    --app urban-realtime-dispatch
```

**参数说明：**

| 参数 | 简写 | 必需 | 说明 |
|------|------|------|------|
| `--carrier-team` | `-t` | 是 | 车队编码 |
| `--date` | `-d` | 是 | 日期 YYYY-MM-DD |
| `--question` | `-q` | 否 | 查询问题 |
| `--interactive` | `-i` | 否 | 交互模式 |
| `--use-llm` | | 否 | 使用 LLM |
| `--refresh-logs` | | 否 | 强制刷新日志 |
| `--system` | | 否 | DongMonitor 系统名 (默认: vrp-brain) |
| `--app` | | 否 | DongMonitor 应用名 (默认: urban-realtime-dispatch) |
| `--verbose` | `-v` | 否 | 详细日志 |

---

### 8.5 查询规划命令

**交互式查询规划** - 用于生成和调试模板：

```bash
# 单次查询规划
python -m total_qa.query \
    --question "动态调度中资源召回的逻辑是什么？" \
    --doc-dir total_qa/data

# 交互模式
python -m total_qa.query --doc-dir total_qa/data --interactive

# 同时生成 ThoughtTemplate
python -m total_qa.query -q "张士成今天排什么班？" --doc-dir total_qa/data --with-template

# 保存模板到文件
python -m total_qa.query -q "张士成今天排什么班？" --doc-dir total_qa/data \
    --with-template --save-template

# 提供标准答案 (生成更高质量的模板)
python -m total_qa.query -q "张士成今天排什么班？" --doc-dir total_qa/data \
    --with-template --answer "张士成今天排的是早班，上班时间是 06:00"
```

**参数说明：**

| 参数 | 简写 | 必需 | 说明 |
|------|------|------|------|
| `--question` | `-q` | 否 | 要规划的问题 |
| `--doc-dir` | | 否 | 文档目录路径 (默认: total_qa/data) |
| `--interactive` | `-i` | 否 | 交互模式 |
| `--with-template` | | 否 | 同时生成 ThoughtTemplate |
| `--save-template` | | 否 | 保存模板到 question_templates 目录 |
| `--template-dir` | | 否 | 自定义模板保存目录 |
| `--answer` | `-a` | 否 | 标准答案 (用于生成更高质量的模板) |
| `--verbose` | `-v` | 否 | 详细日志 |

---

### 8.6 Pipeline 完整流程

**阶段 1 + 阶段 2** - 从人工链路构建和优化模板：

```bash
# 运行完整流程 (阶段1 + 阶段2)
python -m total_qa.main

# 仅运行阶段1 (冷启动模板构建)
python -m total_qa.main --phase1-only

# 调整参数
python -m total_qa.main --agent-rounds 5 --max-iterations 2

# 指定算法设计文档目录 (自动提取链路)
python -m total_qa.main --doc-dir total_qa/data/算法设计区

# 详细日志
python -m total_qa.main --verbose
```

**参数说明：**

| 参数 | 必需 | 说明 |
|------|------|------|
| `--phase1-only` | 否 | 仅运行阶段1 (冷启动模板构建) |
| `--agent-rounds` | 否 | Agent 探索轮数 (默认: 3) |
| `--max-iterations` | 否 | 模板更新迭代轮数 (默认: 2) |
| `--doc-dir` | 否 | 算法设计文档目录 (自动提取链路) |
| `--verbose` | 否 | 详细日志 |

---

### 8.7 模板进化命令

**从错误案例自动进化模板**：

```bash
# 使用配置文件运行
python run_evolution.py

# 首次运行会自动创建 evolution_config.json，修改配置后重新运行
```

**配置文件 `evolution_config.json`：**

```json
{
  "question": "为什么没有给 liguang185 安排任务",
  "answer": "该司机在司机排班中是休息",
  "log_file": "/path/to/log/file.log",
  "partition_name": "driver_schedule",
  "max_iterations": 2
}
```

**其他进化脚本：**

```bash
# 批量进化
python run_batch_evolution.py

# 异步进化
python run_async_evolution.py

# 真实场景进化
python run_real_evolution.py

# 手动问题进化
python run_evolution_with_manual_questions.py
```

---

### 8.8 使用示例

#### 场景 1: 查询司机排班

```bash
# 查询某司机的排班信息
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 \
    -q "张士成今天排什么班？"

# 输出示例:
# ============================================================
# 车队: 010L052  日期: 2026-05-28
# 问题: 张士成今天排什么班？
# ============================================================
#
# 匹配模板: ['司机班次查询']
#
# 答案: 排班: 早班，上班时间: 06:00，下班时间: 次日14:00
```

#### 场景 2: 分析任务分配原因

```bash
# 使用 LLM 分析任务分配原因
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 \
    -q "为什么没有给高保林安排任务？" --use-llm

# 输出示例:
# 【数据摘要】
# - 司机编码: gaobaolin1
# - 排班状态: 休息
# - 累积里程: 1250.5 km
# - 里程排名: 第 5 名 / 共 15 名司机
#
# 【分析建议】
# 该司机今天排班状态为休息，因此没有被分配任务。
# 从里程均衡角度看，该司机累积里程处于中等水平...
```

#### 场景 3: 批量查询司机状态

```bash
# 查询今天休息的司机
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 \
    -q "今天有哪些司机休息？"

# 查询今天在岗的司机及其上下班时间
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 \
    -q "今天在岗的司机有哪些？分别几点上下班？"

# 输出示例:
# 共 15 名司机（休息 3 名，在岗 12 名）
#
# 休息司机 (3 名):
#   - gaobaolin1
#   - liguang185
#   - zhangsc
#
# 在岗司机 (12 名):
#   - driver01: 早班 06:00 - 14:00
#   - driver02: 晚班 14:00 - 次日06:00
#   ...
```

#### 场景 4: 交互式查询

```bash
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 --interactive

# === 日志查询 (交互模式) ===
# 车队: 010L052  日期: 2026-05-28
# 输入问题，输入 q 退出
#
# 问题> 张士成排什么班？
# ...
#
# 问题> 高保林为什么没任务？
# ...
#
# 问题> q
# 退出。
```

---

## 9. 项目特点与创新

### 9.1 架构创新

- **三层分离**：模板层、工具层、数据层独立演进
- **原子工具抽象**：细粒度操作单元，支持灵活组合
- **条件执行支持**：模板内支持条件分支和提前返回

### 9.2 进化机制

- **增量操作**：模板进化采用增量修改而非整体重写
- **三重验证**：结构验证 → 执行验证 → 语义验证确保质量
- **错误分类**：区分检索错误和推理错误，针对性优化

### 9.3 工程实践

- **中文支持**：完整支持中文姓名到拼音编码的自动转换
- **实战导向**：针对物流调度场景设计，支持司机、任务、排班等查询
- **可扩展性**：工具层可灵活扩展新工具，模板层支持自动进化

---

## 10. 依赖关系

### Python 依赖

```
openai>=1.0.0
numpy>=1.24.0
python-dotenv>=1.0.0
sentence-transformers>=2.2.0  # 可选，向量检索
```

### 模块依赖图

```
main.py
    │
    ├── pipeline.py
    │       ├── indexer/partition.py
    │       ├── template_evolution/evolver.py
    │       └── template_updater/updater.py
    │
    ├── llm_client.py
    │
    └── tools/executor.py
            ├── tools/meta_tools.py
            └── log_processor/indexer.py
```

---

## 11. 待完成工作

- [ ] 多步推理引擎完善
- [ ] 模板蒸馏到小模型
- [ ] 更完善的评估指标 (F1/EM)
- [ ] Web UI / API 服务化
- [ ] 更多原子工具扩展
- [ ] 跨场景模板迁移

---

## 12. 参考文献

本项目基于以下论文思想实现：

- **TOTAL: Thought Template Augmented Long-Context Language Models** - 提出使用思维模板作为推理缓存的核心思想

---

## 13. 许可证

MIT License
