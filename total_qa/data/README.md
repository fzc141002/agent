# 数据目录结构规范

## 目录结构

```
total_qa/data/
│
├── logs/                          # 原始日志 (按车队分目录)
│   ├── 010L052/                   # 车队编码
│   │   ├── 2026-05-28.log         # 日期日志
│   │   ├── 2026-05-29.log
│   │   └── ...
│   ├── 558L558/
│   │   ├── 2026-05-26.log
│   │   └── ...
│   └── ...
│
├── index/                         # 日志索引 (按车队+日期)
│   ├── 010L052/
│   │   ├── 2026-05-28_index.json
│   │   └── ...
│   └── ...
│
├── templates/                     # 模板 (不区分车队，通用)
│   ├── single_step_templates.json
│   ├── multi_step_templates.json
│   └── ...
│
├── docs/                          # 算法文档
│   ├── DynamicScheduling/
│   ├── StaticScheduling/
│   └── ...
│
└── output/                        # 临时输出/调试文件
    └── ...
```

## 使用流程

### 1. 放置日志文件

将日志文件放到对应目录，命名规则：
```
total_qa/data/logs/{车队编码}/{YYYY-MM-DD}.log
```

示例：
```
total_qa/data/logs/010L052/2026-05-28.log
total_qa/data/logs/010L052/2026-05-29.log
total_qa/data/logs/558L558/2026-05-26.log
```

### 2. 查询数据

**单次查询：**
```bash
# 查询司机班次
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 -q "张士成今天排什么班？"

# 查询司机任务数量
python -m total_qa.scripts.log_query -t 558L558 -d 2026-05-26 -q "夏丹丹被分配了多少任务？"

# 查询任务块信息
python -m total_qa.scripts.log_query -t 558L558 -d 2026-05-26 -q "任务块6116538从哪里到哪里？"
```

**交互模式：**
```bash
python -m total_qa.scripts.log_query -t 010L052 -d 2026-05-28 -i
```

### 3. 提取模板

```bash
# 提取单步模板
python -m total_qa.scripts.extract_single_step_templates -t 010L052 -d 2026-05-28

# 提取多步模板
python -m total_qa.scripts.extract_multi_step_templates -t 558L558 -d 2026-05-26
```

## 支持的查询类型

| 查询类型 | 示例问题 |
|---------|---------|
| 司机班次 | 张士成今天排什么班？ |
| 司机上班时间 | 庞天旺今天几点上班？ |
| 司机下班时间 | 庞天旺今天几点下班？ |
| 司机无任务原因 | 张亮为什么没有任务？ |
| 司机任务数量 | 夏丹丹被分配了多少任务？ |
| 任务块司机 | 任务块6116538分配给了谁？ |
| 任务块线路 | 任务块6116538从哪里到哪里？ |
| 任务块车辆 | 任务块6116538使用什么车？ |
| 任务块时间 | 任务块6116538几点发车？ |

## 参数说明

| 参数 | 简写 | 说明 |
|-----|-----|-----|
| --carrier-team | -t | 车队编码 (如 010L052) |
| --date | -d | 日期 YYYY-MM-DD |
| --question | -q | 查询问题 |
| --interactive | -i | 交互模式 |
| --verbose | -v | 详细日志 |
