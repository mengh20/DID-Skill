"""
DID (Difference-in-Differences) 分析入口脚本
读取 JSON 配置文件 → 加载数据 → 执行 DID 分析 → 输出三段式报告及图表
用法: python3 scripts/run_analysis.py --input <config.json> --output-dir <dir> [--seed 42]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import warnings
warnings.filterwarnings('ignore')

# 非交互式后端，避免 plt.show() 阻塞
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd

# 添加当前目录到路径，以便导入 DiDiDID_v21
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from DiDiDID_v21 import DiDiDiffinDiff


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config


def resolve_data_path(data_spec, config_dir, output_dir=None):
    """处理数据源：CSV 路径 或 SQL 查询语句

    - 若为字符串且包含空格且含 SELECT/FROM 关键词 → 视为 SQL，通过 sql_executor.py 执行后返回 CSV 路径
    - 否则视为 CSV 文件路径
    """
    if isinstance(data_spec, str) and data_spec.strip():
        # 检测 SQL：包含空格且含 SELECT 和 FROM 关键词
        if " " in data_spec.strip() and any(
            kw in data_spec.upper() for kw in ["SELECT", "FROM"]
        ):
            if output_dir is None:
                raise ValueError("SQL 数据源需要指定 output_dir")
            print("检测到 SQL 查询语句，正在通过 bigdata 执行...")
            script_dir = os.path.dirname(os.path.abspath(__file__))
            sql_exec = os.path.join(script_dir, "sql_executor.py")
            subprocess.check_call([sys.executable, sql_exec, data_spec, output_dir])
            csv_path = os.path.join(output_dir, "sql_result.csv")
            print(f"SQL 执行完成，结果已保存至: {csv_path}")
            return csv_path
        # 否则视为 CSV 路径
        if not os.path.isabs(data_spec):
            candidate = os.path.join(config_dir, data_spec)
            if os.path.exists(candidate):
                return candidate
        return data_spec
    raise ValueError("data 字段必须为 CSV 文件路径 或 SQL 查询语句")


def build_report(config, did_results, output_dir):
    """生成三段式 Markdown 报告"""
    bg = config.get('background', {})
    design = config.get('evaluation_design', {})
    metrics = config.get('metric_info', [])
    colmap = config.get('column_mapping', {})

    lines = []
    lines.append("# 双重差分法 (DID) 评估报告\n")
    lines.append(f"**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ===== 第一部分：背景 =====
    lines.append("---\n")
    lines.append("## 一、评估背景\n")
    if bg.get('business_background'):
        lines.append(f"**业务背景**：{bg['business_background']}\n")
    if bg.get('business_objective'):
        lines.append(f"**业务目标**：{bg['business_objective']}\n")
    if bg.get('policy_change'):
        lines.append(f"**策略变动**：{bg['policy_change']}\n")

    # ===== 第二部分：评估方案 =====
    lines.append("---\n")
    lines.append("## 二、评估方案\n")
    lines.append("### 2.1 评估设计\n")
    aa = design.get('aa_period', [])
    ab = design.get('ab_period', [])
    if aa:
        lines.append(f"- **AA期（处理前）**: {aa[0]} ~ {aa[1]}\n")
    if ab:
        lines.append(f"- **AB期（处理后）**: {ab[0]} ~ {ab[1]}\n")
    if bg.get('treated_unit_info'):
        lines.append(f"- **处理组**：{bg['treated_unit_info']}\n")
    if bg.get('control_units_info'):
        lines.append(f"- **对照组**：{bg['control_units_info']}\n")
    lines.append("\n### 2.2 评估指标\n")
    lines.append("| 指标名称 | 指标类型 | 数据字段 |\n")
    lines.append("|----------|----------|----------|\n")
    for m in metrics:
        fld = m.get('field', '')
        if isinstance(fld, dict):
            fld = f"{fld.get('nume','')}/{fld.get('deno','')}"
        lines.append(f"| {m.get('name','')} | {m.get('type','')} | `{fld}` |\n")
    lines.append("\n### 2.3 重要字段映射\n")
    lines.append(f"- **单元ID列**: `{colmap.get('id_column','')}`\n")
    lines.append(f"- **处理指示列**: `{colmap.get('treatment_indicator_column','')}`\n")
    lines.append(f"- **时间列**: `{colmap.get('date_column','')}`\n")
    cov = config.get('covariates', {})
    if cov.get('numeric') or cov.get('categorical'):
        lines.append("\n### 2.4 协变量\n")
        if cov.get('numeric'):
            lines.append(f"- **数值型**: `{'`, `'.join(cov['numeric'])}`\n")
        if cov.get('categorical'):
            lines.append(f"- **类别型**: `{'`, `'.join(cov['categorical'])}`\n")
        # 如果评估指标中有复合指标，则提示复合指标评估不支持协变量调整
        if any(isinstance(m.get('field', ''), dict) for m in metrics):
            lines.append("**注意**: 复合指标评估不支持协变量调整\n")
    lines.append("\n### 2.5 评估方法\n" if cov.get('numeric') or cov.get('categorical') else "\n### 2.4 评估方法\n")
    lines.append("- **ATT识别与估计**: DID\n")
    lines.append("- **标准误**:\n   + 原子指标 - 按单元聚类的聚类稳健标准误\n   + 复合指标 - Delta method 渐近标准误\n")
    lines.append("- **平行趋势诊断**: 事件研究法\n")

    # ===== 第三部分：评估分析 =====
    lines.append("---\n")
    lines.append("## 三、评估结果\n")
    if did_results is None or len(did_results) == 0:
        lines.append("\n⚠️ 分析未产生有效结果，请检查数据或配置。\n")
    else:
        lines.append("\n### 3.1 效应估计与推断\n")
        lines.append("| 评估指标 | ATT点估计 | 标准误 | 95%置信区间 | P值 | 显著(α=5%) | 相对变化 | 分组趋势图 | 平行趋势诊断 |\n")
        lines.append("|----------|----------|--------|----------|-----|-----------|-------------|----------|----------|\n")
        for r in did_results:
            metric_name = r.get('评估指标','')
            trend_img = f"Trend_{metric_name}.png"
            es_img = f"Event_Study_{metric_name}.png"
            trend_path = os.path.join(output_dir, trend_img)
            es_path = os.path.join(output_dir, es_img)
            trend_cell = f'![{metric_name}分组趋势图]({trend_img})' if os.path.exists(trend_path) else '—'
            pt_status = r.get('平行趋势诊断') or ('通过' if r.get('事前趋势是否平行','') == '是' else '不通过')
            es_cell = f'![{metric_name}事件研究图]({es_img}) {pt_status}' if os.path.exists(es_path) else pt_status
            lines.append(
                f"| {metric_name} "
                f"| {r.get('ATT点估计',''):.4f} "
                f"| {r.get('标准误',''):.4f} "
                f"| {r.get('95%置信区间','')} "
                f"| {r.get('P值',''):.4f} "
                f"| {r.get('是否显著(α=5%)','')} "
                f"| {r.get('相对变化(%)',''):+.2f}% "
                f"| {trend_cell} "
                f"| {es_cell} |\n"
            )
        lines.append("\n### 3.2 结果解读指引\n")
        lines.append("1. **ATT点估计**: 策略/干预对处理组的平均效应估计\n")
        lines.append("2. **P值 < 0.05**: 效应在5%水平上统计显著\n")
        lines.append("3. **相对变化**: ATT点估计对应的相对变化百分比\n")
        lines.append("4. **平行趋势诊断**: 事件研究图中政策前系数应不显著异于零\n")
        lines.append("   - 原子指标：事前系数联合检验P值 > 0.1 → 通过\n")
        lines.append("   - 复合指标（Ratio-DID）：逐期检验事前系数（α=0.05），显著期数为 0 → 通过；否则 → 存疑，事前有x期显著\n")
        lines.append("   - **重要提醒**: 诊断通过不代表平行趋势成立，时期数/样本量较少时检验功效可能不足，请结合业务理解和数据特征综合判断。\n")
        lines.append("5. **其他需确认的识别假设**: ")
        lines.append("   - 无预期效应 (No Anticipation): 在统一的处理时点前，各单元结果变量不受策略/干预影响\n")
        lines.append("   - 稳定单元处理值 (SUTVA): 单元间无干扰，每个单元的潜在结果不依赖于其他单元的处理状态；并且处理水平对所有单元一致，无不同版本的策略/干预\n")
        lines.append("   - 处理效应同质性: 在处理组内，策略/干预的效应对所有单元是同质的\n")
        lines.append("   - 无时变混杂因素: 除关心的策略/干预外，评估周期内没有其他事件/因素能解释结果变量的变化\n")
        lines.append("   除了平行趋势，DID方法还依赖于以上识别假设。需结合业务背景对其进行确认。\n")
    lines.append("\n---\n")
    lines.append("> *报告由 diff-in-diff 技能自动生成*\n")
    return '\n'.join(
        line.rstrip('\n') if line.lstrip().startswith('|') else line
        for line in lines
    )


def main():
    parser = argparse.ArgumentParser(description='DID 分析入口')
    parser.add_argument('--input', required=True, help='JSON 配置文件路径')
    parser.add_argument('--output-dir', default='./did_results', help='输出目录')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    config_path = os.path.abspath(args.input)
    config_dir = os.path.dirname(config_path)
    config = load_config(config_path)

    np.random.seed(args.seed)

    data_path = resolve_data_path(config['data'], config_dir, output_dir)
    if not os.path.exists(data_path):
        print(f"错误: 数据文件不存在: {data_path}")
        sys.exit(1)
    print(f"数据文件: {data_path}")

    colmap = config.get('column_mapping', {})
    id_col = colmap.get('id_column', 'unit_id')
    treat_col = colmap.get('treatment_indicator_column', 'treatment')
    date_col = colmap.get('date_column', 'date')

    design = config.get('evaluation_design', {})
    aa_period = design.get('aa_period', [])
    ab_period = design.get('ab_period', [])
    treatment_start = ab_period[0] if ab_period else None

    metrics = config.get('metric_info', [])
    outcome_vars = []
    for m in metrics:
        fld = m.get('field', '')
        if isinstance(fld, dict):
            outcome_vars.append(fld.get('nume', ''))
        else:
            outcome_vars.append(fld)

    cov = config.get('covariates', {})
    numeric_cov = cov.get('numeric', [])
    categorical_cov = cov.get('categorical', [])

    if not outcome_vars:
        print("错误: metric_info 中未指定有效的结果变量")
        sys.exit(1)
    if treatment_start is None:
        print("错误: evaluation_design.ab_period 未指定，无法确定处理开始时间")
        sys.exit(1)

    print(f"处理开始时间: {treatment_start}")
    print(f"结果变量: {outcome_vars}")

    analyzer = DiDiDiffinDiff(
        data_path=data_path,
        unit_id=id_col,
        treat_var=treat_col,
        time_var=date_col,
        treatment_start=treatment_start,
        numeric_covariates=numeric_cov,
        categorical_covariates=categorical_cov,
        outcome_vars=outcome_vars,
        aa_period=aa_period,
        ab_period=ab_period,
        metric_info=metrics
    )
    analyzer.results_dir = output_dir

    print("\n" + "=" * 60)
    print("开始 DID 分析")
    print("=" * 60)
    results = analyzer.run_full_analysis()

    print("\n" + "=" * 60)
    print("生成评估报告")
    print("=" * 60)
    report_md = build_report(config, results, output_dir)

    report_path = os.path.join(output_dir, 'did_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_md)
    print(f"报告已保存至: {report_path}")

    print("\n" + "=" * 60)
    print("DID 分析完成！")
    print("=" * 60)
    print(f"\n输出文件:")
    print(f"  - {report_path}")
    for m in metrics:
        mname = m.get('name', '')
        trend = os.path.join(output_dir, f'Trend_{mname}.png')
        es = os.path.join(output_dir, f'Event_Study_{mname}.png')
        if os.path.exists(trend):
            print(f"  - {trend}")
        if os.path.exists(es):
            print(f"  - {es}")
    att_csv = os.path.join(output_dir, 'ATT_Estimates.csv')
    if os.path.exists(att_csv):
        print(f"  - {att_csv}")


if __name__ == '__main__':
    main()
