"""
日志实体类型注册表

定义日志中各类实体的解析规则和关键字段
"""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EntityTypeConfig:
    """实体类型配置"""
    name: str                           # 实体类型名称
    dto_pattern: str                    # 日志中的 DTO 匹配模式
    key_fields: list[str]               # 关键字段（用于检索）
    description: str = ""               # 描述
    related_questions: list[str] = field(default_factory=list)  # 相关问题类型


# ── 实体类型注册表 ─────────────────────────────────────────────────────

ENTITY_TYPE_REGISTRY: dict[str, EntityTypeConfig] = {
    # 任务块/静态方案
    "task_block": EntityTypeConfig(
        name="task_block",
        dto_pattern="StaticVehicleDispatchingPlanVoData(",
        key_fields=[
            "id",                   # 任务块ID
            "beginNodeCode",        # 起始站点编码
            "beginNodeName",        # 起始站点名称
            "endNodeCode",          # 目的站点编码
            "endNodeName",          # 目的站点名称
            "planDepartTime",       # 计划发车时间
            "planArriveTime",       # 计划到达时间
            "realDepartTime",       # 实际发车时间
            "realArriveTime",       # 实际到达时间
            "transType",            # 运输类型
            "businessType",         # 业务类型
            "vehicleNumber",        # 车牌号
            "vehicleType",          # 车型
            "carrierType",          # 承运类型 (1=自营, 2=三方)
            "carrierDriverCode",    # 司机编码
            "carrierTeamCode",      # 车队编码
            "routeLineCode",        # 线路编码
            "departWave",           # 发车波次
            "needInfoList",         # 关联需求列表
        ],
        description="任务块/静态方案，包含起止站点、时间、车辆司机等信息",
        related_questions=[
            "某个任务块的详细信息",
            "任务块从哪里到哪里",
            "任务块分配给了哪个司机",
            "任务块使用什么车辆",
        ],
    ),

    # 司机信息
    "driver": EntityTypeConfig(
        name="driver",
        dto_pattern="DriverDTO(",
        key_fields=[
            "driverCode",       # 司机编码
            "driverName",       # 司机姓名
            "scheduleDate",     # 排班日期
            "workGroup",        # 班次信息 (groupName=休息 表示休息)
            "groupName",        # 班次名称
            "groupCode",        # 班次编码
            "attendanceStatus", # 出勤状态
            "vehicleNumberList",# 绑定车辆
            "workTime1Json",    # 班次时间配置
        ],
        description="司机排班信息，包含司机编码、姓名、排班状态等",
        related_questions=[
            "为什么没有给某司机安排任务",
            "司机的排班状态是什么",
            "司机今天是否上班",
        ],
    ),

    # 任务/运单信息
    "task": EntityTypeConfig(
        name="task",
        dto_pattern="TransProposalAlgoDTO(",
        key_fields=[
            "proposalCode",     # 任务编码
            "proposalType",     # 任务类型
            "beginAddress",     # 起始地
            "endAddress",       # 目的地
            "businessType",     # 业务类型
            "transType",        # 运输类型
            "planDepartTime",   # 计划发车时间
            "transportResource",# 运力资源
        ],
        description="运输任务信息，包含任务编码、起止地点、时间等",
        related_questions=[
            "某任务的详细信息",
            "任务从哪里到哪里",
            "任务的计划发车时间",
        ],
    ),

    # 资源信息
    "resource": EntityTypeConfig(
        name="resource",
        dto_pattern="TransportResourceAlgoDTO(",
        key_fields=[
            "carrierCode",      # 承运商编码
            "carrierName",      # 承运商名称
            "carrierType",      # 承运商类型 (自营/三方)
            "carrierTeamCode",  # 车队编码
            "vehicleNumber",    # 车牌号
            "driverCode",       # 司机编码
        ],
        description="运力资源信息，包含承运商、车辆、司机等",
        related_questions=[
            "任务分配给了哪个司机",
            "使用的是自营还是三方资源",
        ],
    ),

    # 班次信息
    "work_group": EntityTypeConfig(
        name="work_group",
        dto_pattern="WorkGroupDTO(",
        key_fields=[
            "groupCode",        # 班次编码
            "groupName",        # 班次名称 (白班/夜班/休息)
            "deptCode",         # 部门编码
            "deptName",         # 部门名称
            "startTime",        # 开始时间
            "endTime",          # 结束时间
            "workTime1Json",    # 班次时间配置 JSON
        ],
        description="班次信息，包含班次名称、时间范围等",
        related_questions=[
            "司机的班次是什么",
            "白班的时间范围",
        ],
    ),

    # 节点地址
    "node": EntityTypeConfig(
        name="node",
        dto_pattern="NodeAddressAlgoDTO(",
        key_fields=[
            "nodeCode",         # 节点编码
            "nodeName",         # 节点名称
            "provinceName",     # 省份
            "cityName",         # 城市
            "countyName",       # 区县
        ],
        description="节点地址信息，包含站点编码、名称、位置等",
        related_questions=[
            "站点的位置信息",
            "任务从哪个站点出发",
        ],
    ),

    # 需求信息
    "need": EntityTypeConfig(
        name="need",
        dto_pattern="AlgoNeedSimpleDTO(",
        key_fields=[
            "transNeedCode",    # 需求编码
            "needType",         # 需求类型
            "beginNode",        # 起始节点
            "endNode",          # 目的节点
            "status",           # 状态
        ],
        description="运输需求信息",
        related_questions=[
            "有哪些待分配的需求",
            "需求的状态是什么",
        ],
    ),

    # 司机累积里程信息（从特殊日志行解析）
    "driver_mileage": EntityTypeConfig(
        name="driver_mileage",
        dto_pattern="司机的累积里程为",  # 特殊模式：xxx司机的累积里程为xxx
        key_fields=[
            "driverCode",       # 司机编码
            "cumulativeMileage",# 累积里程
            "workDays",         # 出勤天数
            "dailyAvgMileage",  # 日均累积里程
        ],
        description="司机累积里程信息，用于里程均衡分析",
        related_questions=[
            "司机的累积里程是多少",
            "里程排名",
            "为什么分配长距离任务",
        ],
    ),

    # 司机任务分配信息（包含本次分配任务总里程）
    "driver_assignment": EntityTypeConfig(
        name="driver_assignment",
        dto_pattern="本次分配任务总里程",  # 特殊模式
        key_fields=[
            "driverCode",           # 司机编码
            "taskCount",            # 任务数量
            "cumulativeMileage",    # 累积里程
            "workDays",             # 出勤天数
            "dailyAvgMileage",      # 日均里程
            "assignedMileage",      # 本次分配任务总里程
        ],
        description="司机任务分配详情，包含本次分配的里程信息",
        related_questions=[
            "司机本次分配了多少里程",
            "任务分配详情",
        ],
    ),
}


def get_entity_type_for_question(question: str) -> list[str]:
    """
    根据问题类型推断需要查询的实体类型

    Args:
        question: 用户问题

    Returns:
        相关的实体类型列表
    """
    question_lower = question.lower()
    relevant_types = []

    for entity_type, config in ENTITY_TYPE_REGISTRY.items():
        for related_q in config.related_questions:
            # 简单的关键词匹配，可以后续用 LLM 增强
            if any(kw in question_lower for kw in related_q.split()):
                relevant_types.append(entity_type)
                break

    return relevant_types if relevant_types else list(ENTITY_TYPE_REGISTRY.keys())
