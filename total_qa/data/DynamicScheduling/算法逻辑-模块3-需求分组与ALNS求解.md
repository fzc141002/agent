# 算法逻辑 - 模块3 - 需求分组与ALNS求解

## 1. 模块概述

需求分组与ALNS求解模块是整体调度流程的**第三步**，也是**最核心最复杂**的模块。负责将所有需求按类型进行分类、分组，并通过ALNS（自适应大邻域搜索）算法进行优化求解，生成最优的需求装箱方案。

**核心职责：**
- 将需求分类为传站需求、非传站需求、虚拟需求
- 传站需求按容器类型（大笼/小笼）和方向（正向/逆向）进行二次分类
- 基于网格关系进行需求整合和跨网格调度处理
- 通过装箱策略（NeedPlanBoxStrategy）将需求装箱（TransBox）
- 验证任务变更可行性
- 生成非传站需求的任务（临调/人工拼单/单独直发）

## 2. 在整体流程中的位置

```
IntegratedDispatchCoordinator.handleNormal()
    └── Step 1-2: 校验 & 资源召回
    └── Step 3: needGroupingService.groupAll(request, taskVehicleResourceInfoMap)  ← 本模块
    │      输出: TransNeedGroupingResult
    │        ├── smallNormalBoxes (小笼正向箱列表)
    │        ├── smallReverseBoxes (小笼逆向箱列表)
    │        ├── bigNormalBoxes (大笼正向箱列表)
    │        ├── bigReverseBoxes (大笼逆向箱列表)
    │        ├── manualCarpoolTasks (人工串点任务)
    │        ├── manualSingleTasks (单独直发任务)
    │        ├── algoOpTasks (算法拼单任务)
    │        └── staticDynamicResult (动静结合结果)
    └── Step 4: taskPlanningService.plan(groupingResult的boxes)
```

## 3. 核心类与接口说明

| 类名 | 类型 | 职责 |
|------|------|------|
| `NeedGroupingService` | 接口 | 定义需求分组的统一入口 |
| `NeedGroupingServiceImpl` | 实现类 | 需求分组核心实现，协调整个分组流程 |
| `NeedPlanBoxStrategy` | 策略类 | 装箱策略，将需求分配到TransBox中 |
| `NeedPlanCrossStrategy` | 策略类 | 非传站跨网格需求处理策略 |
| `NeedPlanVirtualStrategy` | 策略类 | 虚拟需求处理策略（动静结合） |
| `ALNSAlgorithmManager` | 管理器 | ALNS算法的入口和协调器 |
| `ALNSSolver` | 求解器 | ALNS迭代求解的核心逻辑 |
| `MergeSolver` | 求解器 | 尾车需求合并求解器 |
| `BoxManager` | 管理器 | 箱的创建、管理和索引维护 |
| `NeedPreprocessor` | 预处理器 | 需求预处理，分为有TJ/无TJ/尾车需求 |

## 4. 需求分组总体流程

### 4.1 groupAll 主流程

```
groupAll(request, taskVehicleResourceInfoMap)
    ├── Step 0: gridRelationShipMap() - 解析网格关系数据
    ├── Step 1: classifyAllNeeds() - 需求分类
    │   ├── 传站需求 (vehicleUseType = 44, VEHICLE_USE_TYPE_STANDARD)
    │   ├── 非传站需求 (临调: 逆向/定时班车/车队提货)
    │   └── 虚拟需求 (vehicleUseType = 49, VEHICLE_USE_TYPE_VIRTUAL)
    ├── Step 2: processUrbanNeeds() - 处理非传站需求
    │   ├── 人工串点任务 (有carpoolId)
    │   ├── 单独直发任务 (其他)
    │   └── 算法拼单任务 (carpoolType=2且无carpoolId, 当前已注释)
    ├── Step 3: processRegularNeeds() - 处理传站需求（小笼和大笼分别处理）
    │   ├── 按容器类型过滤
    │   ├── 按方向分类（正向transType=10/11, 逆向transType=9/34）
    │   └── 按装卸方式分类（笼装/散装，当前只保留笼装）
    ├── Step 4: validateNeedTaskChangeability() - 验证任务变更可行性
    └── Step 6: buildFinalResult() - 构建最终结果
        └── 对传站需求调用 groupNeedsByNetwork() 进行网格分组和装箱
```

### 4.2 需求分类规则

| 需求类型 | 判定条件 | 处理方式 |
|---------|---------|---------|
| 传站需求 | vehicleUseType = 44 | 按容器类型和方向分类，进入装箱流程 |
| 激活虚拟需求 | vehicleUseType=49 且 isActive=true 且 isNodeNeed=true | 动静结合处理 |
| 未激活虚拟需求 | vehicleUseType=49 且不满足激活条件 | 跳过不处理 |
| 临调需求 | 逆向/定时班车/车队提货 + 无TJ + 距节点<24h + 创建>10min | 归入非传站需求 |
| 静态方案需求 | needHandle=true（在模块1中标记） | 剔除不参与动态调度 |
| 已扫笼无TJ | scanCageFlag=1 且无transJobCode | 剔除（已使用不可再用） |

### 4.3 非传站需求处理

```
processUrbanNeeds(urbanNeeds)
    ├── classifyUrbanNeeds() - 分类
    │   ├── 人工串点: carpoolId != null
    │   └── 单独直发: 其他需求
    ├── generateManualCarpoolTasks() - 人工串点任务生成
    │   └── 按carpoolId分组，等待1分钟后生成任务（确保数据同步完成）
    └── generateSingleDeliveryTasks() - 单独直发任务生成
        └── 每个需求单独生成一个任务
```

### 4.4 传站需求处理

传站需求按两个维度分类：
- **容器类型**: 大笼(containerType=1) / 小笼(containerType=2)
- **运输方向**: 正向(transType=10/11) / 逆向(transType=9/34)

最终形成4组需求，分别进入网格分组和装箱流程。

## 5. 网格分组与装箱策略

### 5.1 网格分组核心流程 (groupNeedsByNetwork)

```
groupNeedsByNetwork(needList, nodeCodeGetter, containerType, netStationRelationMap)
    ├── 1. 转换网格映射: convertToStationNetworkMap() (网络→站点 反转为 站点→网络)
    ├── 2. 分析跨网格需求: analyzeCrossNetworkNeeds()
    │   ├── 有TJ的需求按TJ分组
    │   ├── 判断是否涉及多个网格
    │   ├── 涉及多网格且操作类型为"仅上货"或"可上下货" → 跨网格需求
    │   └── 其他 → 普通需求
    ├── 3. 大笼约束验证: 大笼不允许跨网格调度
    ├── 4. 按网格分组普通需求
    ├── 5. 网格内需求处理: processNetworkGroups()
    │   └── filterAndProcessNeeds() → planBoxStrategy.processNeeds()
    ├── 6. 跨网格需求合并: processCrossNetworkMerging()
    └── 7. 添加跨网格运输箱
```

### 5.2 装箱策略 (NeedPlanBoxStrategy.processNeeds)

```
processNeeds(needList, containerType)
    ├── 1. 预处理: NeedPreprocessor.preprocess()
    │   ├── 有TJ需求: 按transJobCode分组
    │   ├── 无TJ需求: 按线路+发车时间分组
    │   └── 尾车需求: isInTailCar=true的需求
    ├── 2. 初始化BoxManager(容器类型, 最大车型)
    │   ├── 小笼: 最大车型 = VEHICLE_TYPE_42
    │   └── 大笼: 最大车型 = VEHICLE_TYPE_96 (可通过DUCC配置调整)
    ├── 3. 处理有TJ需求: processNeedsWithTj()
    │   ├── 不可上下货(operateType≠2): 全量整合到Box
    │   └── 可上下货(operateType=2):
    │       ├── 单线路: 直接保留
    │       └── 多线路: 选择需求最多的线路保留，其他线路需求释放
    ├── 4. 三方预留BOX需求扣减: processReservedBoxDeduction()
    ├── 5. 处理无TJ需求: processNeedsWithoutTj()
    │   ├── 优化节点: 使用优化方案 processNeedsWithoutTjOptimize()
    │   └── 普通节点: 使用原始方案
    └── 6. 返回最终Box列表
```

### 5.3 任务操作类型 (operateType)

| 操作类型 | 值 | 含义 | 装箱处理 |
|---------|---|------|---------|
| OPERATE_TYPE_NO_CHG | 0 | 不可变更 | 全量整合 |
| OPERATE_TYPE_ADD_ONLY | 1 | 仅可上货 | 全量整合 |
| OPERATE_TYPE_ADD_AND_REMOVE | 2 | 可上货可卸货 | 选择性整合（多线路时仅保留主线路） |

## 6. ALNS算法详细流程

### 6.1 ALNS算法概述

ALNS（Adaptive Large Neighborhood Search，自适应大邻域搜索）是一种元启发式算法，通过交替使用**破坏算子（Destroy）**和**修复算子（Repair）**来探索解空间，并通过**轮盘赌选择机制**自适应调整算子的使用频率。

### 6.2 ALNS核心组件

```
ALNSAlgorithmManager (算法管理器/入口)
    ├── ALNSParameters (算法参数)
    ├── ALNSOperatorRegistry (算子注册表)
    │   ├── Destroy Operators (破坏算子)
    │   │   ├── RandomDestroy - 随机破坏
    │   │   ├── RelatedDestroy - 相关性破坏
    │   │   ├── WorstDestroy - 最差破坏
    │   │   ├── RouteDestroy - 线路破坏
    │   │   └── HistoryDestroy - 历史破坏
    │   └── Repair Operators (修复算子)
    │       ├── GreedyRepair - 贪心修复
    │       ├── NoisyGreedyRepair - 噪声贪心修复
    │       ├── TimeWindowRepair - 时间窗修复
    │       └── RegretRepair - 遗憾修复
    ├── ALNSOperatorSelector (算子选择器)
    │   └── RouletteWheelSelector (轮盘赌选择器)
    │       └── 反应因子(reactionFactor) + 分数因子(scoreFactors)
    └── ALNSAcceptanceCriterion (接受准则)
        └── SimulatedAnnealingAcceptance (模拟退火接受准则)
```

### 6.3 ALNS迭代流程

```
solve(needs, tasks, onBoardNeeds, context)
    ├── 1. 初始解构建: 从现有任务状态构建初始解
    ├── 2. 迭代循环 (maxIterations次)
    │   ├── 2.1 选择算子对: operatorSelector.select()
    │   │   └── 轮盘赌选择 destroy + repair 算子
    │   ├── 2.2 执行破坏: destroyOperator.destroy(solution)
    │   │   └── 从当前解中移除部分需求
    │   ├── 2.3 执行修复: repairOperator.repair(solution)
    │   │   └── 将移除的需求重新插入解中
    │   ├── 2.4 评估新解: 计算成本函数
    │   ├── 2.5 接受判断: acceptanceCriterion.accept()
    │   │   ├── 新解更优 → 接受
    │   │   └── 新解更差 → 以模拟退火概率接受
    │   ├── 2.6 更新最优解
    │   └── 2.7 更新算子权重: operatorSelector.update()
    │       └── 根据解的改进情况调整算子分数
    └── 3. 返回最优解 ALNSSolution
```

### 6.4 破坏算子说明

| 算子 | 策略 | 说明 |
|------|------|------|
| RandomDestroy | 随机移除 | 随机选择需求从解中移除 |
| RelatedDestroy | 相关性移除 | 移除与指定需求相关性高的需求（相似线路/时间） |
| WorstDestroy | 最差移除 | 移除对成本贡献最大的需求 |
| RouteDestroy | 线路移除 | 移除特定线路上的需求 |
| HistoryDestroy | 历史移除 | 基于历史数据移除需求 |

### 6.5 修复算子说明

| 算子 | 策略 | 说明 |
|------|------|------|
| GreedyRepair | 贪心插入 | 将需求插入到成本最低的位置 |
| NoisyGreedyRepair | 噪声贪心插入 | 在贪心插入基础上加入随机噪声，增加多样性 |
| TimeWindowRepair | 时间窗插入 | 考虑时间窗约束的插入策略 |
| RegretRepair | 遗憾插入 | 优先插入"如果不现在插入，将来损失最大"的需求 |

### 6.6 算子选择机制

**轮盘赌选择器 (RouletteWheelSelector)：**
- 每个算子维护一个权重值
- 选择概率 = 权重 / 所有权重之和
- 根据解的改进情况更新分数：
  - σ₁ = 33.0 (新全局最优解)
  - σ₂ = 9.0 (新解优于当前解)
  - σ₃ = 13.0 (新解被接受但未改进)
  - σ₄ = 7.0 (新解被拒绝)
- 权重更新: w = (1-反应因子) × w + 反应因子 × 分数

### 6.7 模拟退火接受准则

```
accept(currentCost, newCost, temperature)
    ├── 新解成本更低 → 一定接受
    └── 新解成本更高 → 以概率 exp(-(newCost - currentCost) / temperature) 接受
```

## 7. 合并求解器 (MergeSolver)

尾车需求合并求解器，在现有组合基础上优化剩余流向的分配，最小化尾车数量。

**算法流程：**
1. 合并优化：尝试将剩余流向的需求合并到现有组合中
2. 新增尾车：为无法合并的流向分配新的尾车
3. 保持existPlan中组合的完整性，不可破坏原有组合

## 8. 任务变更验证 (validateNeedTaskChangeability)

对有TJ编码的传站需求，验证是否可以变更：

```
checkNeedChangeability()
    ├── 司机已扫笼 (scanCageFlag=1) → 不可变更
    ├── 司机已封车 (operateStatus=SEAL) → 不可变更
    ├── 车辆已开始且在2KM以内 → 不可变更
    └── 其他 → 可变更

三方预留处理:
    └── 三方资源正在装车 → 设置预留笼数 + 不可上下货
```

## 9. 关键数据结构

| 数据结构 | 说明 |
|---------|------|
| `TransNeedGroupingResult` | 分组结果，包含4组Box列表和3类任务列表 |
| `TransBox` / `EnhancedTransBox` | 运输箱，包含需求映射(needsMap)和操作类型 |
| `ALNSSolution` | ALNS求解结果，包含成本和未分配需求 |
| `ALNSContext` | ALNS算法上下文 |
| `NeedClassificationResult` | 需求分类结果（传站/非传站/虚拟） |
| `CrossNetworkContext` | 跨网格需求分析结果 |
| `PreprocessResult` | 预处理结果（有TJ/无TJ/尾车需求） |