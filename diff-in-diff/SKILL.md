---
name: diff-in-diff
description: 基于双重差分法 (Difference-in-Differences, DID) 的全量评估 / 因果推断分析。接受面板数据 + 指定格式 JSON 配置输入，支持多指标评估，智能体先审查修复数据质量再运行脚本，输出三段式 Markdown 报告（含趋势图、事件研究图、ATT 估计表）。
---

# Difference-in-Differences (DID) 分析

**脚本只做执行，审查和修复由智能体完成。**

## 触发场景

当用户提到以下关键词时，智能体调用此技能：

- "双重差分"
- "DID"
- "difference-in-differences"
- "diff-in-diff"
- "平行趋势"

## Workflow

### Step 0: 技能安装 & 环境检查

按照 INSTALLATION.md 的要求，执行安装和检查。特别注意 Python 版本强制要求 3.10 及以上，否则一些功能无法正常实现。

#### 检查结果汇总

检查完成后，汇总输出如下格式：

```
## 环境检查结果

| 检查项 | 状态 |
|--------|------|
| diff-in-diff 技能 | 已安装 |
| Python 环境 | Python 3.x.x (3.10+) |
| pandas | 已安装 |
| numpy | 已安装 |
| scipy | 已安装 |
| matplotlib | 已安装 |
| pyfixest | 已安装 |

所有依赖检查通过，开始执行分析流程。
```

### Step 1: 收集评估信息

若用户未指定 JSON 配置文件，则展示以下内容给用户，让其按此规范填写（**不要在用户未指定的情况下自行猜测输入文件是什么**）：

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

将用户填写的 JSON 保存为 `config.json`，供后续分析使用。

在有了明确的标准化 JSON 输入后，智能体执行以下步骤：
读入 JSON → 若 `data` 为字符串：包含空格且含 `SELECT`/`FROM` 关键词则视为 SQL，调用 `sql_executor.py` 从 bigdata 拉取结果写为 CSV；否则视为 CSV 路径读取 → 确认 `column_mapping`, `metric_info[].field`, `covariates`。

> **SQL 数据源前提：** 需本地浏览器（Chrome / Edge / Arc）已登录 `bigdata.xiaojukeji.com`，且 `scripts/get_ddc_cookie.py` 能正常获取 DDC ticket。SQL 建议使用列别名（`SELECT city_id, date, treatment, order_count FROM ...`），避免 `SELECT *`。

> **注意：** DID 分析要求面板数据格式，每个单元-时间组合唯一。数据中必须包含处理指示变量（0-1 值）。

### Step 2: 审查并修复 CSV

以下步骤中，**禁止更改 JSON 配置 `data` 以外的字段**；如需修复，**复制一份 CSV 数据文件，并对新的 CSV 进行修改**。

**总体目标：** 让 CSV 格式规范，确保 `date_column` 的值能与 JSON `aa_period`/`ab_period` 字段比较，`treatment_indicator_column` 为 0-1 数值且仅对干预后的处理组单元为 1（其余情况下为 0）。

先用以下命令快速诊断（**即使快速诊断未显示问题，也不能跳过后续的审查步骤**）：

```python
import pandas as pd
df = pd.read_csv("data.csv")
print("date:", df[date_col].dtype, df[date_col].head(3).tolist())
print("treated:", df[treated_col].value_counts().to_dict())
print("treated units:", df[df[treated_col].astype(str).str.lower().isin(['true','1'])][id_col].unique().tolist())
print("outcome cols:", {v: df[v].dtype for v in outcome_vars})
print("covariate cols:", {v: df[v].dtype for v in (numeric_cov + categorical_cov)})
print("nulls:", df.isnull().sum().to_dict())
```

**步骤 1 — 日期列：** 结合 `aa_period`、`ab_period`、CSV 日期列名和日期数据理解日期列语义，尝试转为可与 AA/AB 期比较的格式。失败则报错。

**步骤 2 — 干预时间：** 以 CSV 的干预指示列（0-1 值）为准确定评估对象。`ab_period[0]` 为干预开始时间，确保 CSV 中处理组在干预前为 0、干预后为 1。

**注意：** JSON 的 AA/AB 期区间必须是 CSV 数据时间范围的子集。CSV 中无任何处理组（干预列全为 0）则报错。

**步骤 3 — 干预列格式合规：** 确保为 0/1 整数或布尔型（`True`/`False`→`1`/`0`，`Yes`/`No`→`1`/`0`）。全为空或缺失则报错。

**步骤 4 — 结果变量列检查：** 确保 `metric_info` 中各指标对应的列存在且为数值类型。缺失列则报错。

**步骤 5 — 单元格级缺失值检查：** 检查结果变量列（含复合指标的分子/分母列）与协变量列是否存在单元格级缺失（NaN/NA/空值），并观察缺失是否集中于特定处理组或特定时期。

- **若无缺失：** 直接进入 Step 3。
- **若有缺失：** 向用户汇报缺失情况（各列缺失数量、缺失在处理组/对照组及 AA/AB 期上的分布模式），并请用户结合业务逻辑选择处理方式：
  - 线性插值（按单元内时间序列插值）
  - 全 0 填充（将缺失值替换为 0）
  - 剔除单元（删除含缺失的整个单元，维持面板结构）
  - 剔除时期（删除含缺失的整个时期，维持样本量）
  - 不做处理（保留缺失直接进入评估）
  - 其他自定义方式（由用户描述）

  按用户选择的方案复制并修改 CSV 后进入 Step 3。
- **有缺失时，必须提醒用户，若不对缺失值进行处理：**
  - **复合指标：** Ratio-DID 的 ATT 估计及其标准误均不可用——缺失会使 `sum(分子)/sum(分母)` 产生偏差（单边缺失时比率被抬高或压低），且标准误计算会被 NaN 污染。脚本运行时会对此**显式报错中止**该指标的评估，不会静默产出结果。
  - **原子指标：** TWFE 回归会忽视面板数据中含缺失的行。其 ATT 估计仅当缺失机制完全随机（MCAR）或仅依赖于模型已含变量（MAR，如缺失只与单元/时间固定效应或协变量相关）时才可用（相合但损失效率）；若缺失与结果误差相关（MNAR），估计不再相合，结论不可信。

**兜底：** 尽最大努力修复；仅当 `aa_period`/`ab_period` 缺失或处理单元完全不可确定时向用户报错。

### Step 3: 执行分析

若用户未指定输出目录，则默认为智能体当前工作目录下的 `did_output/`。执行分析脚本：

```bash
python3 scripts/run_analysis.py --input <config.json> --output-dir <dir> [--seed 42]
```

### Step 4: 展示结果

三段式 Markdown 报告：背景 → 评估方案 → 评估分析。

## Output

| 文件 | 说明 |
|------|------|
| `did_report.md` | 三段式报告 |
| `Trend_{指标}.png` | 处理组 vs 对照组时间趋势图 |
| `Event_Study_{指标}.png` | 事件研究图（含平行趋势检验） |
| `ATT_Estimates.csv` | ATT 估计结果汇总表 |
