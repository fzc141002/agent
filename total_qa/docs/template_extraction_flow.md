# 模板提取流程

## 流程概览

```
日志文件 (.log)
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│  1. 日志解析 (LogParser)                                      │
│     - 识别 DTO 模式 (如 DriverDTO, TransProposalAlgoDTO)      │
│     - 提取字段值 (处理嵌套 DTO 和 JSON)                        │
│     - 输出 ParsedEntity 列表                                  │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│  2. 索引构建 (LogIndexer)                                     │
│     - 按 entity_type 分组                                     │
│     - 按 entity_id 索引                                       │
│     - 按字段值索引 (支持快速查询)                              │
│     - 补充关联信息 (如 groupCode -> workTime1Json)            │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│  3. 模板提取 (SingleStepExtractor / MultiStepExtractor)      │
│     - 加载实体数据                                            │
│     - 构建实体关系 (司机-任务-任务块)                          │
│     - 生成问题                                                │
│     - 验证问题 (查询索引确认答案)                              │
│     - 提取模板                                                │
│     - 合并相似模板                                            │
│     - 计算 score (H-M)                                        │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
模板文件 (templates/*.json)
```

## 1. 日志解析层

### 1.1 实体类型注册 (`entity_types.py`)

定义日志中各类实体的解析规则：

```python
ENTITY_TYPE_REGISTRY = {
    "task_block": EntityTypeConfig(
        name="task_block",
        dto_pattern="StaticVehicleDispatchingPlanVoData(",  # DTO 匹配模式
        key_fields=["id", "beginNodeName", "endNodeName", ...],
        description="任务块/静态方案",
        related_questions=["某个任务块的详细信息", ...],
    ),
    "driver": EntityTypeConfig(
        dto_pattern="DriverDTO(",
        key_fields=["driverCode", "driverName", "groupName", ...],
    ),
    "task": EntityTypeConfig(
        dto_pattern="TransProposalAlgoDTO(",
        key_fields=["proposalCode", "beginAddress", "endAddress", ...],
    ),
    ...
}
```

### 1.2 解析器 (`parser.py`)

**核心功能：**
- 识别日志行中的 DTO 模式
- 提取 DTO 括号内的字段
- 处理嵌套 DTO 和 JSON 字段

**关键方法：**
```python
class LogParser:
    def parse_file_iter(self, log_path) -> Iterator[ParsedEntity]:
        """迭代式解析日志文件"""
        for line in log_file:
            for entity_type in target_types:
                if dto_pattern in line:
                    fields = self._extract_entity(line, entity_type)
                    yield ParsedEntity(entity_type, entity_id, fields, ...)

    def _extract_dto_content(self, line, start_idx) -> str:
        """提取 DTO 括号内内容，正确处理嵌套括号和 JSON"""

    def _extract_nested_fields(self, fields, entity_type) -> dict:
        """从嵌套 DTO 字符串中提取关键信息"""
        # 例如: driverSchedule=DriverScheduleDTO(scheduleDate=2026-05-26, ...)
        # 提取出: scheduleDate=2026-05-26
```

**处理嵌套结构：**
- `()` 括号嵌套：跟踪深度，正确匹配
- `{}` JSON 嵌套：识别 JSON 字段，使用 json.loads 解析
- 嵌套字段提取：通过正则提取嵌套 DTO 中的关键字段

### 1.3 输出数据结构

```python
@dataclass
class ParsedEntity:
    entity_type: str              # 实体类型 (driver, task, task_block)
    entity_id: str                # 实体唯一标识 (driverCode, proposalCode, id)
    fields: dict[str, Any]        # 提取的字段字典
    source_line: str              # 原始日志行
    line_number: int              # 行号
```

## 2. 索引构建层 (`indexer.py`)

### 2.1 索引结构

```python
@dataclass
class EntityIndex:
    by_id: dict[str, list[dict]]      # entity_id -> [entities]
    by_field: dict[str, dict]          # field_name -> value -> [entity_keys]
    by_key: dict[str, dict]            # 复合键 (entity_id::scheduleDate) -> entity
    entities: list[dict]               # 所有实体列表
```

### 2.2 核心功能

```python
class LogIndexer:
    def build_index(self, log_path) -> dict[str, int]:
        # 1. 解析日志
        entities = self._parser.parse_file_iter(log_path)

        # 2. 补充关联信息 (groupCode -> workTime1Json)
        group_time_map = {...}
        for entity in entities:
            if entity.fields.get("groupCode") in group_time_map:
                entity.fields["workTime1Json"] = group_time_map[...]

        # 3. 建立索引
        for entity in entities:
            # 按 ID 索引
            index.by_id[entity_id].append(entity_data)
            # 按字段索引
            for field_name, field_value in entity.fields.items():
                index.by_field[field_name][value_str].append(entity_key)

    def query(self, entity_type, field_name=None, field_value=None) -> list[dict]:
        """查询实体，支持按字段值过滤"""
```

### 2.3 关联信息补充

```python
# 建立 groupCode -> workTime1Json 映射
for entity in entities:
    if entity.entity_type in ["work_group", "driver"]:
        code = entity.fields.get("groupCode")
        work_time = entity.fields.get("workTime1Json")
        if code and work_time:
            group_time_map[code] = work_time

# 给相同 groupCode 的实体补充 workTime1Json
for entity in entities:
    if entity.fields.get("groupCode") in group_time_map:
        entity.fields["workTime1Json"] = group_time_map[code]
```

## 3. 模板提取层

### 3.1 单步模板提取 (`extract_single_step_templates.py`)

**单步模板定义：** 只需要一次查询就能回答的问题

```python
QUESTION_TEMPLATES = [
    {
        "category": "司机班次查询",
        "template": "{driver_name}今天排什么班？",
        "query_type": "driver_schedule",
        "target_source": "driver",
        "answer_field": "groupName",
    },
    ...
]
```

**提取流程：**

```python
class SingleStepTemplateExtractor:
    def __init__(self, indexer):
        self._build_driver_index()  # 构建司机索引

    def generate_questions(self, max_per_template=5):
        """从实体数据生成问题"""
        for qt in QUESTION_TEMPLATES:
            for driver in drivers:
                question = qt["template"].format(driver_name=name)
                yield SingleStepQuestion(...)

    def validate_question(self, q):
        """执行查询验证问题答案"""
        result = self.indexer.query(q.query_params)
        return {"valid": answer is not None, "actual_answer": answer}

    def extract_template(self, q, validation):
        """从问题-答案对提取模板"""
        return ThoughtTemplate(
            template_name=f"{q.category}模板",
            reason_flow=[...],
            input_vars=["driverCode", "driverName"],
            output_var=answer_field,
            example={"question": ..., "answer": ...},
        )

    def merge_templates(self, templates):
        """合并相同类别的模板"""
        # 合并示例，计算 score = hit_count - miss_count
```

### 3.2 多步模板提取 (`extract_multi_step_templates.py`)

**多步模板定义：** 需要多次查询或关联多个实体才能回答的问题

```python
QUESTION_TEMPLATES = [
    {
        "category": "司机任务数量查询",
        "template": "{driver_name}被分配了多少个任务？",
        "requires": ["driver_with_tasks"],
        "answer_type": "count",
    },
    {
        "category": "任务块司机查询",
        "template": "任务块{block_id}分配给了哪个司机？",
        "requires": ["task_block"],
        "answer_type": "driver_name",
    },
    ...
]
```

**实体关系构建：**

```python
def _load_entities(self):
    # 解析日志
    entities = self.parser.parse_file_iter(self.log_path)

    # 按类型分组
    self.drivers = {}           # driverCode -> fields
    self.tasks = {}             # proposalCode -> fields
    self.task_blocks = {}       # block_id -> fields

    # 构建关系
    self.task_by_driver = {}    # driverCode -> [proposalCodes]
    self.blocks_by_driver = {}  # driverCode -> [block_ids]

def _build_relations(self):
    # 司机 -> 任务数量
    # 司机 -> 任务块数量
    # 司机 -> 班次状态
```

**验证逻辑（重要）：**

```python
def generate_questions(self):
    # 司机无任务原因查询 - 需要同时检查 task 和 task_block
    for driver_code in drivers:
        has_task = driver_code in self.task_by_driver
        has_block = driver_code in self.blocks_by_driver

        if has_task or has_block:
            continue  # 有任务，跳过

        # 只有真正没有任务的才生成问题
        reason = "休息" if "休息" in group_name else "未分配任务"
        yield MultiStepQuestion(
            query_steps=[
                {"step": 1, "action": "查询司机", ...},
                {"step": 2, "action": "查询任务分配", ...},
                {"step": 3, "action": "查询任务块分配", ...},  # 双重验证
            ],
        )
```

### 3.3 模板数据结构

```python
@dataclass
class ThoughtTemplate:
    template_id: str              # 唯一标识
    template_name: str            # 模板名称
    description: str              # 描述
    target_source: str            # 查询目标 (driver, task, task_block)
    reason_flow: list[str]        # 推理步骤
    input_vars: list[str]         # 输入变量
    output_var: str               # 输出变量
    example: dict                 # 示例问题和答案

    # 运行时状态
    score: float = 0.0            # score = hit_count - miss_count
    hit_count: int = 0            # 命中次数
    miss_count: int = 0           # 失误次数
```

## 4. 使用方法

### 4.1 提取单步模板

```bash
python -m total_qa.scripts.extract_single_step_templates \
    --log total_qa/data/010L052.log \
    --output total_qa/data/templates/single_step_templates.json \
    --max-per-template 5 \
    -v
```

### 4.2 提取多步模板

```bash
python -m total_qa.scripts.extract_multi_step_templates \
    --log total_qa/data/cde38f0978614554a9b0a266d4381643.log \
    --output total_qa/data/templates/multi_step_templates.json \
    --max-per-template 5 \
    -v
```

### 4.3 输出示例

```json
{
  "template_id": "TID_9ac43d",
  "template_name": "司机任务数量查询模板",
  "description": "多步查询：司机任务数量查询",
  "target_source": "driver,task",
  "reason_flow": [
    "查询司机: {'entity_type': 'driver', 'driverCode': 'zhangdongxu41'}",
    "查询司机的任务: {'entity_type': 'task', 'driverCode': 'zhangdongxu41'}",
    "统计任务数量: {}"
  ],
  "input_vars": ["driverCode", "driverName"],
  "output_var": "result",
  "example": {
    "questions": ["张东续被分配了多少个任务？", ...],
    "answers": ["4", ...]
  },
  "score": 4,
  "hit_count": 4,
  "miss_count": 0
}
```

## 5. 当前支持的实体类型

| 实体类型 | DTO 模式 | 主要字段 |
|---------|---------|---------|
| task_block | StaticVehicleDispatchingPlanVoData | id, beginNodeName, endNodeName, vehicleNumber, carrierDriverCode |
| driver | DriverDTO | driverCode, driverName, groupName, workTime1Json |
| task | TransProposalAlgoDTO | proposalCode, beginAddress, endAddress, transportResource |
| work_group | WorkGroupDTO | groupCode, groupName, workTime1Json |
| resource | TransportResourceAlgoDTO | carrierCode, vehicleNumber, driverCode |
| node | NodeAddressAlgoDTO | nodeCode, nodeName, cityName |
| need | AlgoNeedSimpleDTO | transNeedCode, beginNode, endNode |

## 6. 当前支持的模板类型

### 单步模板 (4个)
1. 司机班次查询模板
2. 司机上班时间查询模板
3. 司机下班时间查询模板
4. 司机出勤状态查询模板

### 多步模板 (9个)
1. 司机任务数量查询模板
2. 司机无任务原因查询模板
3. 任务司机查询模板
4. 司机任务详情查询模板
5. 任务块司机查询模板
6. 任务块线路查询模板
7. 任务块车辆查询模板
8. 任务块时间查询模板
9. 司机任务块数量查询模板
