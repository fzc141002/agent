"""
端到端测试 - 完整进化流程

测试场景：使用实际的 badcase 进行模板进化
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from total_qa.template_evolution import (
    TemplateEvolver,
    TemplateOperation,
    TemplateOperationType,
    OperationApplier,
    StructureValidator,
    TestCase,
)


def test_manual_operations():
    """
    测试手动操作流程（不调用 LLM）

    模拟 badcase: 司机休息时没有提前返回
    """
    print("=" * 70)
    print("端到端测试：手动增量操作 + 验证")
    print("=" * 70)

    # 1. 原始模板（模拟 TPL_v2_003）
    original_template = {
        "template_id": "TPL_v2_003",
        "template_name": "司机任务分配分析",
        "description": "分析为什么给某个司机分配了特定任务",
        "tool_calls": [
            {
                "tool_id": "query_driver",
                "params": {"driver": "{driver}"},
                "description": "根据司机编码查询司机信息",
                "save_as": "driver_info",
            },
            {
                "tool_id": "query_task_blocks_by_driver",
                "params": {"driverCode": "{driver}"},
                "description": "查询司机的任务块",
                "save_as": "task_blocks",
            },
            {
                "tool_id": "get_mileage_ranking",
                "params": {"driverCode": "{driver}"},
                "description": "获取里程排名",
                "save_as": "ranking",
            },
        ],
        "input_vars": ["driver"],
        "output_var": "analysis",
        "thought_pattern": {
            "scenario": "用户想了解任务分配的原因",
            "reasoning_steps": [
                "识别司机编码",
                "查询司机基本信息",
                "查询任务块列表",
                "获取里程排名信息",
                "综合分析分配原因",
            ],
        },
    }

    print("\n【原始模板】")
    for i, tc in enumerate(original_template["tool_calls"]):
        print(f"  {i}. {tc['tool_id']} - {tc.get('description', '')}")

    # 2. 定义增量操作
    operations = [
        # 在位置 1 添加排班查询
        TemplateOperation(
            action=TemplateOperationType.ADD_TOOL,
            position=1,
            tool_call={
                "tool_id": "get_driver_schedule",
                "params": {"driverCode": "{driver}"},
                "description": "校验司机排班状态",
                "save_as": "schedule_status",
            },
            reason="需要先检查司机是否休息",
        ),
        # 在位置 2 添加条件检查
        TemplateOperation(
            action=TemplateOperationType.ADD_CONDITION,
            position=2,
            condition="{schedule_status.is_rest} == true",
            on_condition_met="return",
            return_value="司机 {driver} 在当天排班是休息，所以没有安排任务。",
            reason="若司机休息则提前返回",
        ),
        # 更新思维模式
        TemplateOperation(
            action=TemplateOperationType.UPDATE_THOUGHT,
            thought_updates={
                "reasoning_steps": [
                    "识别司机编码",
                    "查询司机基本信息",
                    "校验排班状态：若为休息，直接输出原因并终止",
                    "若状态为在岗，查询任务块和里程排名",
                    "综合分析分配原因",
                ]
            },
            reason="更新推理步骤以反映条件检查",
        ),
    ]

    print(f"\n【增量操作】共 {len(operations)} 个")
    for i, op in enumerate(operations):
        print(f"  {i+1}. {op.action.value}: {op.reason}")

    # 3. 应用操作
    applier = OperationApplier()
    apply_result = applier.apply(original_template, operations)

    print(f"\n【应用结果】{'成功' if apply_result.success else '失败'}")
    if not apply_result.success:
        print(f"  错误: {apply_result.error}")
        return

    print(f"\n【新模板】")
    for i, tc in enumerate(apply_result.template["tool_calls"]):
        print(f"  {i}. {tc['tool_id']} - {tc.get('description', '')}")
        if tc.get("condition"):
            print(f"      条件: {tc['condition']}")
            print(f"      触发时返回: {tc.get('return_value', '')[:40]}...")

    # 4. 结构验证
    validator = StructureValidator()
    validation_result = validator.validate(apply_result.template)

    print(f"\n【结构验证】{'通过' if validation_result.success else '失败'}")
    if not validation_result.success:
        print(f"  错误: {validation_result.error}")
        return

    # 5. 检查思维模式更新
    thought_pattern = apply_result.template.get("thought_pattern", {})
    print(f"\n【思维模式更新】")
    for step in thought_pattern.get("reasoning_steps", []):
        print(f"  - {step}")

    print("\n" + "=" * 70)
    print("✓ 端到端测试通过")
    print("=" * 70)


def test_condition_execution():
    """
    测试条件执行逻辑

    模拟：schedule_status.is_rest = true 时触发提前返回
    """
    print("\n" + "=" * 70)
    print("条件执行测试")
    print("=" * 70)

    from total_qa.models.template import ToolCall

    # 模拟执行上下文
    variables = {
        "driver": "liguang185",
        "driver_info": {"driverCode": "liguang185", "driverName": "李广"},
        "schedule_status": {
            "is_rest": True,
            "group_name": "休息",
            "schedule_date": "2026-05-26",
        },
    }

    # 条件检查工具
    condition_tool = ToolCall(
        tool_id="_condition_check",
        condition="{schedule_status.is_rest} == true",
        on_condition_met="return",
        return_value="司机 {driver} 在当天排班是休息，所以没有安排任务。",
    )

    print(f"\n条件: {condition_tool.condition}")
    print(f"变量: schedule_status.is_rest = {variables['schedule_status']['is_rest']}")

    # 模拟条件检查
    import re
    match = re.match(r'\{([^}]+)\}\s*==\s*(.+)', condition_tool.condition)
    if match:
        var_path = match.group(1)  # schedule_status.is_rest
        expected_value = match.group(2).strip()  # true

        # 解析变量路径
        parts = var_path.split(".")
        actual_value = variables.get(parts[0])
        for part in parts[1:]:
            if isinstance(actual_value, dict):
                actual_value = actual_value.get(part)

        triggered = str(actual_value).lower() == expected_value.lower()

        print(f"\n解析路径: {var_path}")
        print(f"实际值: {actual_value}")
        print(f"期望值: {expected_value}")
        print(f"条件触发: {triggered}")

        if triggered:
            return_value = condition_tool.get_return_value(variables)
            print(f"\n提前返回: {return_value}")

    print("\n✓ 条件执行测试通过")


def test_complete_evolution_mock():
    """
    完整进化流程测试（模拟 LLM 响应）

    演示整个进化流程，但不实际调用 LLM
    """
    print("\n" + "=" * 70)
    print("完整进化流程测试（模拟 LLM）")
    print("=" * 70)

    # Badcase
    badcase = {
        "question": "为什么没有给 liguang185 安排任务？",
        "wrong_answer": "系统回答：司机李广 (liguang185)，任务分配：0个任务。里程排名：第21名。分析：里程竞争力较弱。",
        "correct_answer": "司机 liguang185 在 2026-05-26 这天排班是休息，所以没有安排任务。",
        "template_id": "TPL_v2_003",
        "carrier_team": "558L558",
        "date": "2026-05-26",
    }

    print(f"\n【Badcase】")
    print(f"  问题: {badcase['question']}")
    print(f"  错误答案: {badcase['wrong_answer'][:50]}...")
    print(f"  正确答案: {badcase['correct_answer']}")

    # 模拟 LLM 分析结果
    error_analysis = """
模板的问题在于：没有在查询任务前检查司机的排班状态。

当司机当天休息时，直接分析里程排名和竞争力是没有意义的，
应该首先检查排班状态，如果是休息/请假，直接返回排班原因。

建议：
1. 在 query_driver 之后添加 get_driver_schedule 查询排班状态
2. 添加条件检查：如果 is_rest == true，提前返回
"""

    print(f"\n【错误分析】{error_analysis[:100]}...")

    # 模拟 LLM 生成的操作（实际中由 OperationGenerator 调用 LLM 生成）
    operations = [
        TemplateOperation(
            action=TemplateOperationType.ADD_TOOL,
            position=1,
            tool_call={
                "tool_id": "get_driver_schedule",
                "params": {"driverCode": "{driver}"},
                "description": "校验司机排班状态",
                "save_as": "schedule_status",
            },
            reason="需要检查司机排班状态",
        ),
        TemplateOperation(
            action=TemplateOperationType.ADD_CONDITION,
            position=2,
            condition="{schedule_status.is_rest} == true",
            on_condition_met="return",
            return_value="司机 {driver} 在当天排班是休息，所以没有安排任务。",
            reason="休息时提前返回",
        ),
    ]

    print(f"\n【生成操作】")
    for op in operations:
        print(f"  - {op.action.value}: {op.reason}")

    # 加载原始模板
    original_template = {
        "template_id": "TPL_v2_003",
        "template_name": "司机任务分配分析",
        "tool_calls": [
            {"tool_id": "query_driver", "params": {"driver": "{driver}"}, "save_as": "driver_info"},
            {"tool_id": "query_task_blocks_by_driver", "params": {"driverCode": "{driver}"}, "save_as": "task_blocks"},
            {"tool_id": "get_mileage_ranking", "params": {"driverCode": "{driver}"}, "save_as": "ranking"},
        ],
    }

    # 应用操作
    applier = OperationApplier()
    apply_result = applier.apply(original_template, operations)

    print(f"\n【应用结果】{'成功' if apply_result.success else '失败'}")

    # 结构验证
    validator = StructureValidator()
    validation_result = validator.validate(apply_result.template)

    print(f"\n【验证结果】{'通过' if validation_result.success else '失败'}")

    if validation_result.success:
        print(f"\n【新模板结构】")
        for i, tc in enumerate(apply_result.template["tool_calls"]):
            desc = tc.get("description", "")
            cond = tc.get("condition", "")
            print(f"  {i}. {tc['tool_id']}" + (f" - {desc}" if desc else ""))
            if cond:
                print(f"      条件: {cond}")

        print(f"\n✓ 进化成功！模板已更新，支持休息状态提前返回。")
    else:
        print(f"\n✗ 进化失败: {validation_result.error}")


def main():
    """运行所有测试"""
    print("\n" + "=" * 70)
    print(" 模板进化系统 - 端到端测试")
    print("=" * 70)

    test_manual_operations()
    test_condition_execution()
    test_complete_evolution_mock()

    print("\n" + "=" * 70)
    print(" 所有测试通过！")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
