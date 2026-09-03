
# 双重差分法 (DID) 分析技能

## 简介

`diff-in-diff` 是一项基于双重差分法（Difference-in-Differences）的全量评估 / 因果推断技能。准备一份面板数据和一份 JSON 配置，告诉智能体即可自动完成全流程。

## JSON 配置文件

### 示例

```jsonc
{
  // ===== 必选字段 =====

  "evaluation_design": {            // 评估方案设计（必选）
    "aa_period": [                   // AA期（干预前）[开始, 结束]
      "2025-01-01",
      "2025-01-14"
    ],
    "ab_period": [                   // AB期（干预后）[开始, 结束]
      "2025-01-15",
      "2025-01-30"
    ]
  },

  "metric_info": [                  // 评估指标列表（必选）
    {
      "name": "订单量",               // 指标含义（在报告中显示的名称）
      "type": "原子指标",             // 指标类型（"原子指标" 或 "复合指标"）
      "field": "order_count"         // 原子指标列名
    },
    {
      "name": "收入",
      "type": "原子指标",
      "field": "revenue"
    },
    {
      "name": "客单价",
      "type": "复合指标",
      "field": {
        "nume": "revenue",           // 复合指标分子列名
        "deno": "order_count"        // 复合指标分母列名
      }
    }
  ],

  "column_mapping": {              // 数据源列名映射（必选）
    "id_column": "city_id",         // 单元标识列名
    "treatment_indicator_column": "treatment",  // 干预指示列名（0-1 变量）
    "date_column": "date"           // 日期列名
  },

  "data": "data.csv",              // 数据源：CSV 路径 或 SQL 语句（含空格则视为 SQL）

  // ===== 可选字段 =====

  "covariates": {                  // 协变量（可选，用于提高估计精度）
    "numeric": ["temperature", "humidity"],     // 数值型协变量
    "categorical": ["weather"]                  // 类别型协变量
  },

  "background": {                  // 背景信息（可选，仅用于报告展示，不影响评估结果）
    "treated_unit_info": "前20个城市",           // 评估对象描述
    "control_units_info": "后30个城市",          // 对照对象描述
    "business_background": "评估城市政策对业务指标的影响",  // 业务背景
    "business_objective": "量化政策干预的因果效应，支持后续运营决策",  // 业务目标
    "policy_change": "2025年1月15日起实施新政策"  // 策略变动
  }
}
```

### 必选 vs 可选

| 字段 | 必选 | 说明 |
|------|------|------|
| `evaluation_design` | ✅ | 评估方案 |
| `metric_info` | ✅ | 指标列表。`type: "原子指标"` 时 `field` 为列名；`type: "复合指标"` 时 `field` 为 `{"nume": "<分子列名>", "deno": "<分母列名>"}`。 |
| `column_mapping` | ✅ | 数据源重要列名映射 |
| `data` | ✅ | CSV 文件路径 或 SQL 查询语句 |
| `covariates` | ❌ | 协变量，用于提高估计精度。复合指标评估不支持协变量调整。 |
| `background` | ❌ | 背景信息，不影响分析 |

### 说明：SQL 语句作为数据源

除 CSV 文件路径外，`data` 字段也支持直接填写 SQL 查询语句，脚本会自动从「提取工具」平台 ( https://bigdata.xiaojukeji.com/ddc_fetch_tools/sql.html ) 拉取结果并以 CSV 格式保存在本地。例如：

```jsonc
"data": "SELECT city_id, `date`, treatment, order_count, revenue FROM ds_center_dev.did_test_data"
```

SQL 语句中需包含空格和 `SELECT`/`FROM` 关键字（脚本以此区分 SQL 和 CSV 路径）。执行流程：

1. 从本地浏览器（Chrome/Edge/Arc）获取 bigdata Cookie
2. 将 SQL 包裹为 `to_json(collect_list(struct(*)))` 并提交查询任务；若取数平台不支持该语法，尝试以 `collect_list(named_struct(...))` 直接查表，结果仍为单行 JSON；若前两种策略均因引擎兼容性失败（如老 Hive 不支持 `collect_list`），回退为 `COLLECT_SET` + `CONCAT_WS` 管道分隔打包，绕过语法限制
3. 轮询任务状态直至完成，拉取结果并解析为 CSV
4. 后续分析流程与 CSV 数据源一致

**前提条件**：

- 本地浏览器（Chrome/Edge/Arc）已登录 `bigdata.xiaojukeji.com` 且 `ddc_ticket` cookie 当前有效
- SQL 建议使用列别名，避免 `SELECT *`；注意 `date` 等保留字需用反引号包裹

## CSV 数据文件

面板数据格式，每行一个单元在一个时间点上的观测值。至少需要 `column_mapping` 指定的三列 + 各指标的 `field` 列。

### 示例

```csv
city_id,date,treatment,order_count,revenue,temperature,humidity,weather
1,2025-01-01,0,133.7,2140.4,5.8,44.29,阴
1,2025-01-02,0,116.66,2133.05,10.04,60.26,雨
...
1,2025-01-15,1,143.65,2239.29,1.46,52.7,阴
...
50,2025-01-30,0,150.34,1253.2,4.17,57.67,雨
```

### 列说明

| 列名（示例） | 建议类型 | 对应 JSON 字段 | 是否必需 | 说明 |
|-------------|---------|-------------|---------|------|
| `city_id` | string / int | `column_mapping.id_column` | ✅ | 单元标识，每个单元取值唯一 |
| `date` | date | `column_mapping.date_column` | ✅ | 时间列，建议用 `yyyy-mm-dd` 格式 |
| `treatment` | int (0/1) | `column_mapping.treatment_indicator_column` | ✅ | 干预指示列：0 (未干预) / 1 (已干预)。处理组在 AB 期前为 0，AB 期起为 1；对照组全为 0。 |
| `order_count` | float | `metric_info[0].field` | ✅ | 原子型评估指标，或复合型评估指标的分子 or 分母，列名任意，需在 `metric_info[0].field` 中对应声明 |
| `revenue`, ... | float | `metric_info[...].field` | ❌ | 同上 |
| `temperature`, `humidity`, `weather`, ... | float / string | `covariates.numeric` / `covariates.categorical` | ❌ | 协变量 |

其他多余列（如有）会被忽略。

## 怎么用

告诉智能体：

> "调用 diff-in-diff 技能，进行 DID 评估，配置是 xxx.json，将输出保存在 did_output/ 目录下"

智能体会自动：

1. 🐍 检查 Python 环境（Python ≥ 3.10），缺包自动安装
2. 📋 加载 JSON，若 `data` 字段是 SQL 则从 bigdata 拉取数据写为 CSV，确认列映射
3. 🔍 审查数据质量（日期格式、干预标记、结果变量类型等），尽可能自动修复
4. 📊 对每个指标分别运行 DID 分析（效应估计与推断，平行趋势诊断）
5. 📝 生成三段式 Markdown 报告

## 输出

- `did_report.md` — 三段式报告（背景 / 方案 / 结果）
- `Trend_{指标}.png` — 处理组 vs 对照组时间趋势图
- `Event_Study_{指标}.png` — 事件研究图（含平行趋势检验）
- `ATT_Estimates.csv` — ATT 估计结果汇总表

## 注意事项

| 项目 | 说明 |
|------|------|
| 数据审查 | 智能体会自动诊断并修复常见数据质量问题，处理组单元判定以数据的干预指示列为准，干预时间以 JSON 的 `ab_period[0]` 为准。 |
| 原子指标 | 使用 TWFE 回归估计 ATT，标准误按单元聚类 |
| 复合指标 | 使用 Ratio-DID 估计量 + Delta method 渐近标准误，暂不支持协变量调整 |
| 平行趋势诊断 | 原子指标采用事前系数联合 Wald 检验；复合指标采用事前逐期效应检验 |
| 协变量 | 直接作为线性项加入 TWFE 回归模型 |
