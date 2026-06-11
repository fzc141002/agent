"""
测试增量操作和验证模块

验证：
1. 增量操作生成和应用
2. 条件执行
3. 三重验证
"""
import json
import os
import sys

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from total_qa.template_evolution.operations import (
    TemplateOperation,
    TemplateOperationType,
    OperationGenerator,
    CommonOperations,
)
from total_qa.template_evolution.applier import (
    OperationApplier,
    apply_operations,
)
from total_qa.template_evolution.validator import (
    StructureValidator,
    ValidationResult,
    TestCase,
)


def test_operations():
    """测试增量操作"""
    print("=" * 60)
    print("测试 1: 增量操作定义")
    print("=" * 60)

    # 创建一个添加条件检查的操作
    op = CommonOperations.add_rest_check(position=2)
    print(f"操作: {op.to_dict()}")

    # 从字典反序列化
    op_dict = op.to_dict()
    op2 = TemplateOperation.from_dict(op_dict)
    print(f"反序列化: {op2.to_dict()}")

    assert op.action == op2.action
    assert op.condition == op2.condition
    print("✓ 增量操作测试通过\n")


def test_applier():
    """测试操作应用器"""
    print("=" * 60)
    print("测试 2: 操作应用器")
    print("=" * 60)

    # 原始模板
    template = {
        "template_id": "TEST_001",
        "template_name": "测试模板",
        "tool_calls": [
            {"tool_id": "query_driver", "params": {"driver": "{driver}"}, "save_as": "driver_info"},
            {"tool_id": "query_task_blocks_by_driver", "params": {"driverCode": "{driver}"}, "save_as": "task_blocks"},
        ],
    }

    print(f"原始模板: {len(template['tool_calls'])} 个工具调用")
    for i, tc in enumerate(template["tool_calls"]):
        print(f"  {i}. {tc['tool_id']}")

    # 应用操作：在位置 1 添加排班查询
    operations = [
        TemplateOperation(
            action=TemplateOperationType.ADD_TOOL,
            position=1,
            tool_call={
                "tool_id": "get_driver_schedule",
                "params": {"driverCode": "{driver}"},
                "description": "获取排班状态",
                "save_as": "schedule_status",
            },
            reason="需要检查排班状态",
        ),
        TemplateOperation(
            action=TemplateOperationType.ADD_CONDITION,
            position=2,
            condition="{schedule_status.is_rest} == true",
            on_condition_met="return",
            return_value="司机当天休息，未安排任务",
            reason="休息时提前返回",
        ),
    ]

    applier = OperationApplier()
    result = applier.apply(template, operations)

    print(f"\n应用结果: {'成功' if result.success else '失败'}")
    print(f"新模板: {len(result.template['tool_calls'])} 个工具调用")
    for i, tc in enumerate(result.template["tool_calls"]):
        print(f"  {i}. {tc.get('tool_id')} - {tc.get('description', '')}")
        if tc.get("condition"):
            print(f"      条件: {tc['condition']}")
            print(f"      触发时: {tc['on_condition_met']}")

    assert result.success
    assert len(result.template["tool_calls"]) == 4
    print("✓ 操作应用器测试通过\n")


def test_structure_validator():
    """测试结构验证器"""
    print("=" * 60)
    print("测试 3: 结构验证器")
    print("=" * 60)

    validator = StructureValidator()

    # 测试有效模板
    valid_template = {
        "template_id": "TEST_001",
        "template_name": "测试模板",
        "tool_calls": [
            {"tool_id": "query_driver", "params": {"driver": "{driver}"}, "save_as": "driver_info"},
        ],
    }

    result = validator.validate(valid_template)
    print(f"有效模板验证: {'通过' if result.success else '失败'}")
    assert result.success

    # 测试无效模板 - 缺少必需字段
    invalid_template = {
        "template_id": "TEST_002",
        # 缺少 template_name 和 tool_calls
    }

    result = validator.validate(invalid_template)
    print(f"无效模板验证: {'失败' if not result.success else '通过'}")
    print(f"错误信息: {result.error}")
    assert not result.success

    # 测试无效模板 - tool_id 不存在
    invalid_tool_template = {
        "template_id": "TEST_003",
        "template_name": "测试模板",
        "tool_calls": [
            {"tool_id": "invalid_tool_id", "params": {}},
        ],
    }

    result = validator.validate(invalid_tool_template)
    print(f"无效 tool_id 验证: {'失败' if not result.success else '通过'}")
    print(f"错误信息: {result.error}")
    assert not result.success

    print("✓ 结构验证器测试通过\n")


def test_tool_call_condition():
    """测试 ToolCall 条件执行"""
    print("=" * 60)
    print("测试 4: ToolCall 条件执行")
    print("=" * 60)

    from total_qa.models.template import ToolCall

    # 创建条件检查工具
    condition_tool = ToolCall(
        tool_id="_condition_check",
        condition="{schedule_status.is_rest} == true",
        on_condition_met="return",
        return_value="司机 {driver} 当天休息，未安排任务",
    )

    print(f"工具ID: {condition_tool.tool_id}")
    print(f"条件: {condition_tool.condition}")
    print(f"是否条件检查: {condition_tool.is_condition_check()}")

    # 测试返回值替换
    variables = {"driver": "gaobaolin1"}
    return_value = condition_tool.get_return_value(variables)
    print(f"返回值: {return_value}")

    assert condition_tool.is_condition_check()
    assert "gaobaolin1" in return_value
    print("✓ ToolCall 条件执行测试通过\n")


def test_full_flow():
    """测试完整流程"""
    print("=" * 60)
    print("测试 5: 完整进化流程（模拟）")
    print("=" * 60)

    # 1. 原始模板
    original_template = {
        "template_id": "TPL_v2_003",
        "template_name": "司机任务分配分析",
        "description": "分析为什么给某个司机分配了特定任务",
        "tool_calls": [
            {"tool_id": "query_driver", "params": {"driver": "{driver}"}, "description": "查询司机信息", "save_as": "driver_info"},
            {"tool_id": "query_task_blocks_by_driver", "params": {"driverCode": "{driver}"}, "description": "查询任务块", "save_as": "task_blocks"},
            {"tool_id": "get_mileage_ranking", "params": {"driverCode": "{driver}"}, "description": "获取里程排名", "save_as": "ranking"},
        ],
        "input_vars": ["driver"],
        "output_var": "analysis",
    }

    print("原始模板:")
    for i, tc in enumerate(original_template["tool_calls"]):
        print(f"  {i}. {tc['tool_id']}")

    # 2. 模拟 LLM 生成的操作（实际使用时会调用 LLM）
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
            reason="需要先检查排班状态",
        ),
        # 在位置 2 添加条件检查（排班查询后）
        TemplateOperation(
            action=TemplateOperationType.ADD_CONDITION,
            position=2,
            condition="{schedule_status.is_rest} == true",
            on_condition_met="return",
            return_value="司机 {driver} 在当天排班是休息，所以没有安排任务。",
            reason="若休息则提前返回",
        ),
        # 更新思维模式
        TemplateOperation(
            action=TemplateOperationType.UPDATE_THOUGHT,
            thought_updates={
                "reasoning_steps": [
                    "识别司机编码",
                    "查询司机基本信息",
                    "校验排班状态：若为休息或请假，直接输出排班原因并终止",
                    "若状态为在岗，查询任务块和里程排名",
                    "综合分析分配原因",
                ]
            },
            reason="更新推理步骤以反映条件检查",
        ),
    ]

    # 3. 应用操作
    applier = OperationApplier()
    apply_result = applier.apply(original_template, operations)

    print(f"\n应用结果: {'成功' if apply_result.success else '失败'}")
    print(f"新模板工具调用:")
    for i, tc in enumerate(apply_result.template["tool_calls"]):
        desc = tc.get("description", "")
        cond = tc.get("condition", "")
        print(f"  {i}. {tc['tool_id']}" + (f" - {desc}" if desc else ""))
        if cond:
            print(f"      条件: {cond}")

    # 4. 结构验证
    validator = StructureValidator()
    validate_result = validator.validate(apply_result.template)

    print(f"\n结构验证: {'通过' if validate_result.success else '失败'}")
    if not validate_result.success:
        print(f"错误: {validate_result.error}")

    assert apply_result.success
    assert validate_result.success
    print("✓ 完整流程测试通过\n")


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print(" 增量操作模块测试")
    print("=" * 60 + "\n")

    test_operations()
    test_applier()
    test_structure_validator()
    test_tool_call_condition()
    test_full_flow()

    print("=" * 60)
    print(" 所有测试通过！")
    print("=" * 60)


if __name__ == "__main__":
    main()
