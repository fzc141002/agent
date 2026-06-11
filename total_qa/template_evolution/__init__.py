"""
模板进化模块

提供模板的增量修改和验证能力。

核心组件:
1. operations: 增量操作定义
2. applier: 操作应用器
3. validator: 模板验证器
4. evolver: 进化器（整合上述组件）

使用方式:
    from total_qa.template_evolution import evolve_template_from_badcase

    result = evolve_template_from_badcase(
        question="为什么没有给 liguang185 安排任务？",
        wrong_answer="系统回答：里程竞争力较弱...",
        correct_answer="司机当天休息，未安排任务",
        template_id="TPL_v2_003",
        carrier_team="558L558",
        date="2026-05-26",
        apply=True,
    )
"""
from total_qa.template_evolution.operations import (
    TemplateOperation,
    TemplateOperationType,
    OperationGenerator,
    CommonOperations,
)
from total_qa.template_evolution.applier import (
    OperationApplier,
    ApplyResult,
    apply_operations,
    apply_single_operation,
)
from total_qa.template_evolution.validator import (
    TemplateValidator,
    ValidationResult,
    TestCase,
    StructureValidator,
    ExecutionValidator,
    ResultValidator,
)
from total_qa.template_evolution.evolver import (
    TemplateEvolver,
    EvolutionResult,
    FailedCase,
    evolve_template_from_badcase,
)

__all__ = [
    # 操作
    "TemplateOperation",
    "TemplateOperationType",
    "OperationGenerator",
    "CommonOperations",
    # 应用器
    "OperationApplier",
    "ApplyResult",
    "apply_operations",
    "apply_single_operation",
    # 验证
    "TemplateValidator",
    "ValidationResult",
    "TestCase",
    "StructureValidator",
    "ExecutionValidator",
    "ResultValidator",
    # 进化器
    "TemplateEvolver",
    "EvolutionResult",
    "FailedCase",
    "evolve_template_from_badcase",
]
