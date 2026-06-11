# 模板进化系统改进方案

## 一、问题分析

当前模板进化系统存在两个核心问题：

### 1. 执行层面不可控
- LLM 直接生成整个模板 JSON，可能生成无效的工具调用
- 缺少验证环节，无法确保进化后的模板可执行
- 缺少回滚机制

### 2. 表达能力不足
- 线性 `tool_calls` 无法表达条件分支逻辑
- 缺少「推理合成」能力
- 无法实现「休息时提前终止」这类逻辑

## 二、设计方案

### 2.1 增量操作定义

用有限的操作类型替代「生成整个模板」：

```python
class TemplateOperationType(Enum):
    """模板增量操作类型"""
    ADD_TOOL = "add_tool"           # 在指定位置添加工具调用
    REMOVE_TOOL = "remove_tool"     # 删除指定位置的工具调用
    MODIFY_TOOL = "modify_tool"     # 修改工具调用的参数
    ADD_CONDITION = "add_condition" # 添加条件分支（新架构支持）
    ADD_OUTPUT = "add_output"       # 添加输出转换规则
```

### 2.2 条件分支能力

扩展 `ToolCall` 支持「前置条件」和「提前返回」：

```python
@dataclass
class ToolCall:
    tool_id: str
    params: dict
    description: str
    save_as: str = ""

    # 新增：条件执行
    condition: str = ""           # 执行条件，如 "{schedule_status.is_rest} == true"
    on_condition_met: str = ""    # 条件满足时的行为: "skip" | "return" | "continue"
    return_value: str = ""        # 提前返回时的返回值模板
```

### 2.3 验证环节

进化后必须通过三重验证：

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  结构验证   │ ──► │  执行验证   │ ──► │  结果验证   │
└─────────────┘     └─────────────┘     └─────────────┘
     │                    │                    │
     ▼                    ▼                    ▼
 - tool_id 存在     - 能正常执行        - 输出与 correct_answer 一致
 - 参数名正确       - 无报错            - 或语义相似度 > 阈值
 - 结构完整         - 返回有效数据
```

### 2.4 完整流程

```
Badcase 输入
    │
    ▼
错误分析 (LLM)
    │
    ▼
生成增量操作 (LLM)  ◄─── 只生成操作，不生成整个模板
    │
    ▼
应用操作生成新模板
    │
    ▼
┌─────────────────────────────────────┐
│           验证环节                    │
│  1. 结构验证: 工具ID、参数、结构      │
│  2. 执行验证: 模拟执行是否成功        │
│  3. 结果验证: 输出是否正确            │
└─────────────────────────────────────┘
    │
    ├── 验证通过 ──► 保存新模板
    │
    └── 验证失败 ──► 回滚 + 记录失败 + 尝试其他方案
```

## 三、实现计划

### 阶段 1：增量操作模块

**文件**: `total_qa/template_evolution/operations.py`

1. 定义 `TemplateOperation` 数据类
2. 实现 `OperationApplier` 类：将操作应用到模板
3. 定义操作生成的 LLM prompt 模板

### 阶段 2：验证模块

**文件**: `total_qa/template_evolution/validator.py`

1. `StructureValidator`: 验证模板结构
   - tool_id 存在于 ToolRegistry
   - 参数名与工具定义匹配
   - 必需字段完整

2. `ExecutionValidator`: 验证执行
   - 使用 ToolExecutor 模拟执行
   - 捕获执行错误

3. `ResultValidator`: 验证结果
   - 使用 LLM 判断输出与正确答案的语义相似度
   - 或使用规则匹配

### 阶段 3：条件分支支持

**文件**: `total_qa/models/template.py` (修改)

1. 扩展 `ToolCall` 数据类
2. 实现 `ToolExecutor` 的条件判断逻辑
3. 支持提前返回

### 阶段 4：进化流程重构

**文件**: `total_qa/template_evolution_v2.py` (重构)

1. 集成增量操作生成
2. 集成三重验证
3. 实现回滚和重试机制

## 四、关键代码设计

### 4.1 增量操作

```python
@dataclass
class TemplateOperation:
    """模板增量操作"""
    action: TemplateOperationType
    position: int = 0              # 操作位置（tool_calls 索引）
    tool_call: dict | None = None  # 新增/修改的工具调用

    # 条件相关
    condition: str = ""            # 条件表达式
    on_condition_met: str = ""     # skip | return
    return_value: str = ""         # 返回值模板

    # LLM 生成的说明
    reason: str = ""               # 为什么需要这个操作

    def to_dict(self) -> dict:
        return {
            "action": self.action.value,
            "position": self.position,
            "tool_call": self.tool_call,
            "condition": self.condition,
            "on_condition_met": self.on_condition_met,
            "return_value": self.return_value,
            "reason": self.reason,
        }
```

### 4.2 条件执行示例

进化后的模板 `TPL_v2_003`:

```json
{
  "tool_calls": [
    {
      "tool_id": "query_driver",
      "params": {"driver": "{driver}"},
      "save_as": "driver_info"
    },
    {
      "tool_id": "get_driver_schedule",
      "params": {"driverCode": "{driver}"},
      "save_as": "schedule_status"
    },
    {
      "tool_id": "check_condition",
      "condition": "{schedule_status.is_rest} == true",
      "on_condition_met": "return",
      "return_value": "司机 {driver} 在当天排班是休息，所以没有安排任务。",
      "description": "检查是否休息"
    },
    {
      "tool_id": "query_task_blocks_by_driver",
      "params": {"driverCode": "{driver}"},
      "save_as": "task_blocks"
    },
    {
      "tool_id": "get_mileage_ranking",
      "params": {"driverCode": "{driver}"},
      "save_as": "ranking"
    }
  ]
}
```

### 4.3 验证流程

```python
class TemplateValidator:
    """模板验证器"""

    def __init__(self, tool_registry: ToolRegistry, tool_executor: ToolExecutor):
        self.tool_registry = tool_registry
        self.tool_executor = tool_executor

    def validate(self, template: ThoughtTemplate, test_case: dict) -> ValidationResult:
        """
        验证模板

        Args:
            template: 待验证的模板
            test_case: 测试用例，包含 question, correct_answer, carrier_team, date
        """
        # 1. 结构验证
        structure_result = self._validate_structure(template)
        if not structure_result.success:
            return structure_result

        # 2. 执行验证
        exec_result = self._validate_execution(template, test_case)
        if not exec_result.success:
            return exec_result

        # 3. 结果验证
        return self._validate_result(exec_result.output, test_case["correct_answer"])
```

## 五、目录结构

```
total_qa/
├── template_evolution/
│   ├── __init__.py
│   ├── operations.py        # 增量操作定义
│   ├── applier.py           # 操作应用器
│   ├── validator.py         # 验证器
│   └── evolver.py           # 进化器（重构）
├── models/
│   └── template.py          # 扩展 ToolCall
└── tools/
    └── executor.py          # 支持条件执行
```

## 六、实施步骤

1. **第一步**: 实现 `operations.py` 和 `applier.py`
2. **第二步**: 实现 `validator.py`
3. **第三步**: 扩展 `ToolCall` 和 `ToolExecutor`
4. **第四步**: 重构进化流程
5. **第五步**: 测试验证
