"""
双重差分（DID）分析工具包
作者：李柯润
版本：2.1 (S.E. well-aligned with R/Stata)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 导入PyFixest
from pyfixest.estimation import feols

# 设置中文字体
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


class DiDiDiffinDiff:
    """
    双重差分（DID）分析工具类
    支持TWFE估计、事件研究、平行趋势检验等功能
    """

    def __init__(self, data_path, unit_id=None, treat_list=None, treat_var=None, time_var=None, treatment_start=None,
                 numeric_covariates=None, categorical_covariates=None, outcome_vars=None,
                 aa_period=None, ab_period=None, metric_info=None):
        """
        初始化DID分析器

        参数:
        ----------
        data_path : str
            数据文件路径（CSV格式）
        unit_id : str
            单元ID字段名
        treat_list : list, 可选
            处理单元ID列表
        treat_var : str
            处理变量字段名（0-1变量）
        time_var : str
            时间变量字段名
        treatment_start : 同时间字段类型
            策略上线首期
        numeric_covariates : list, 可选
            数值型协变量字段名列表
        categorical_covariates : list, 可选
            类别型协变量字段名列表
        outcome_vars : list
            结果变量（评估指标）字段名列表

        返回:
        ----------
        DiDiDiffinDiff实例
        """
        # 存储输入参数
        self.data_path = data_path
        self.unit_id = unit_id
        self.treat_list = treat_list if treat_list is not None else []
        self.treat_var = treat_var
        self.time_var = time_var
        self.treatment_start = treatment_start
        self.aa_period = aa_period if aa_period else []
        self.ab_period = ab_period if ab_period else []
        self.metric_info = metric_info if metric_info else []
        # 解析复合指标：{metric_name: (nume, deno)}
        self._composite_metrics = {}
        for m in self.metric_info:
            fld = m.get('field', '')
            if isinstance(fld, dict) and 'nume' in fld and 'deno' in fld:
                self._composite_metrics[m.get('name', '')] = (fld['nume'], fld['deno'])
        self.numeric_covariates = numeric_covariates if numeric_covariates is not None else []
        self.categorical_covariates = categorical_covariates if categorical_covariates is not None else []
        self.outcome_vars = outcome_vars

        # 数据存储
        self.data = None
        self.processed_data = None

        # 结果存储
        self.att_results = {}
        self.event_study_results = {}
        self.models = {}

        # 结果保存目录（由调用方设置，如 run_analysis.py 的 --output-dir）
        self.results_dir = None

        # 验证输入
        self._validate_inputs()

    def _validate_inputs(self):
        """验证输入参数"""
        if not self.outcome_vars or len(self.outcome_vars) == 0:
            raise ValueError("结果变量列表不能为空")

        if not isinstance(self.outcome_vars, list):
            raise ValueError("结果变量应为列表格式")

    def load_and_preprocess_data(self):
        """
        加载并预处理数据

        返回:
        ----------
        pandas.DataFrame: 预处理后的数据
        """
        print("正在加载数据...")

        # 读取数据
        self.data = pd.read_csv(self.data_path)

        # 补充声明处理组
        if self.treat_var not in self.data.columns and self.treat_list:
            self.data[self.unit_id] = self.data[self.unit_id].astype(str)
            self.data[self.treat_var] = 0
            self.data.loc[self.data[self.unit_id].isin(self.treat_list), self.treat_var] = 1

        # 检查必需字段（含复合指标的分子分母）
        required_fields = [self.unit_id, self.treat_var, self.time_var] + self.outcome_vars
        for metric_name, (nume, deno) in self._composite_metrics.items():
            required_fields.extend([nume, deno])
        missing_fields = [field for field in required_fields if field not in self.data.columns]
        if missing_fields:
            raise ValueError(f"数据中缺少以下必需字段: {missing_fields}")

        # 检查协变量字段
        all_covariates = self.numeric_covariates + self.categorical_covariates
        missing_cov = [cov for cov in all_covariates if cov not in self.data.columns]
        if missing_cov:
            warnings.warn(f"以下协变量在数据中不存在，将被忽略: {missing_cov}")
            self.numeric_covariates = [cov for cov in self.numeric_covariates if cov not in missing_cov]
            self.categorical_covariates = [cov for cov in self.categorical_covariates if cov not in missing_cov]

        # ---- 统一时间格式 ----
        if pd.api.types.is_numeric_dtype(self.data[self.time_var]):
            time_values = self.data[self.time_var]
            treatment_start_val = self.treatment_start
        else:
            try:
                time_values = pd.to_datetime(self.data[self.time_var])
                treatment_start_val = pd.to_datetime(self.treatment_start)
            except:
                unique_times = sorted(self.data[self.time_var].unique())
                time_mapping = {t: i for i, t in enumerate(unique_times)}
                time_values = self.data[self.time_var].map(time_mapping)
                treatment_start_val = time_mapping.get(self.treatment_start, 0)

        # 验证 AA/AB 期是数据时间范围的子集
        data_min, data_max = time_values.min(), time_values.max()
        if self.aa_period:
            aa_start = pd.to_datetime(self.aa_period[0]) if not pd.api.types.is_numeric_dtype(time_values) else self.aa_period[0]
            aa_end = pd.to_datetime(self.aa_period[1]) if not pd.api.types.is_numeric_dtype(time_values) else self.aa_period[1]
            if aa_start < data_min or aa_end > data_max:
                raise ValueError(f"AA期 [{self.aa_period[0]}, {self.aa_period[1]}] 超出数据时间范围")
        if self.ab_period:
            ab_start = pd.to_datetime(self.ab_period[0]) if not pd.api.types.is_numeric_dtype(time_values) else self.ab_period[0]
            ab_end = pd.to_datetime(self.ab_period[1]) if not pd.api.types.is_numeric_dtype(time_values) else self.ab_period[1]
            if ab_start < data_min or ab_end > data_max:
                raise ValueError(f"AB期 [{self.ab_period[0]}, {self.ab_period[1]}] 超出数据时间范围")

        # ---- 识别处理组单元 & 修正干预列为时间变化型 ----
        # 1. 任意时期 treatment==1 的单元即为处理组
        treated_units = self.data.loc[self.data[self.treat_var].astype(str).str.lower().isin(['true', '1']), self.unit_id].unique()
        if len(treated_units) == 0:
            raise ValueError("CSV 中没有任何处理组单元（treatment 列全为 0/False）")
        # 2. 创建静态分组指示列（用于事件研究等场景）
        self.data['_treated_group'] = self.data[self.unit_id].isin(treated_units).astype(int)
        # 3. 修正干预列：处理组在 treatment_start 起为 1，之前为 0；对照组始终为 0
        self.data[self.treat_var] = (self.data['_treated_group'] == 1) & (time_values >= treatment_start_val)
        self.data[self.treat_var] = self.data[self.treat_var].astype(int)

        # 验证 AB 期范围内存在处理组数据
        if self.ab_period:
            ab_start = pd.to_datetime(self.ab_period[0]) if not pd.api.types.is_numeric_dtype(time_values) else self.ab_period[0]
            ab_end = pd.to_datetime(self.ab_period[1]) if not pd.api.types.is_numeric_dtype(time_values) else self.ab_period[1]
            ab_mask = (time_values >= ab_start) & (time_values <= ab_end)
            if self.data[ab_mask & (self.data[self.treat_var] == 1)].shape[0] == 0:
                raise ValueError("AB 期范围内无处理组数据，无法进行 DID 分析")

        # ---- 按 AA/AB 期过滤面板数据 ----
        if self.aa_period and self.ab_period:
            aa_start = pd.to_datetime(self.aa_period[0]) if not pd.api.types.is_numeric_dtype(time_values) else self.aa_period[0]
            aa_end = pd.to_datetime(self.aa_period[1]) if not pd.api.types.is_numeric_dtype(time_values) else self.aa_period[1]
            ab_start = pd.to_datetime(self.ab_period[0]) if not pd.api.types.is_numeric_dtype(time_values) else self.ab_period[0]
            ab_end = pd.to_datetime(self.ab_period[1]) if not pd.api.types.is_numeric_dtype(time_values) else self.ab_period[1]
            period_mask = (
                ((time_values >= aa_start) & (time_values <= aa_end)) |
                ((time_values >= ab_start) & (time_values <= ab_end))
            )
            self.data = self.data[period_mask].copy()
            # 过滤后重新计算 time_values
            if pd.api.types.is_numeric_dtype(self.data[self.time_var]):
                time_values = self.data[self.time_var]
            else:
                time_values = pd.to_datetime(self.data[self.time_var])

        # ---- 创建 DID 变量 ----
        # 重新确定 treatment_start_val（过滤后时间值可能变化）
        if pd.api.types.is_numeric_dtype(self.data[self.time_var]):
            time_values = self.data[self.time_var]
            treatment_start_val = self.treatment_start
        else:
            time_values = pd.to_datetime(self.data[self.time_var])
            treatment_start_val = pd.to_datetime(self.treatment_start)

        # 创建Post变量
        self.data['Post'] = (time_values >= treatment_start_val).astype(int)

        # 创建DID交互项
        self.data['Treat_Post'] = self.data[self.treat_var] * self.data['Post']

        # 创建相对时间变量（用于事件研究）
        if pd.api.types.is_numeric_dtype(self.data[self.time_var]):
            self.data['rel_time'] = self.data[self.time_var] - self.treatment_start
        else:
            time_values = pd.to_datetime(self.data[self.time_var])
            treatment_start_dt = pd.to_datetime(self.treatment_start)
            self.data['rel_time'] = (time_values - treatment_start_dt).dt.days

        print(f"相对时间范围: {self.data['rel_time'].min()} 到 {self.data['rel_time'].max()}")

        # 修正样本量计算：用 _treated_group 统计处理组/对照组单元数
        n_treated = self.data.loc[self.data['_treated_group'] == 1, self.unit_id].nunique()
        n_control = self.data.loc[self.data['_treated_group'] == 0, self.unit_id].nunique()
        print(f"数据加载完成: {self.data.shape[0]}行, {self.data.shape[1]}列")
        print(f"处理组单元数: {n_treated}")
        print(f"对照组单元数: {n_control}")
        print(f"处理前时期数: {self.data[self.data['Post'] == 0][self.time_var].nunique()}")
        print(f"处理后时期数: {self.data[self.data['Post'] == 1][self.time_var].nunique()}")

        self.processed_data = self.data.copy()
        return self.processed_data

    def plot_trends(self, outcome_var, metric_name=None, save_fig=True):
        """
        绘制处理组和对照组的结果变量时间趋势图

        参数:
        ----------
        outcome_var : str
            结果变量名
        metric_name : str, 可选
            指标显示名称
        save_fig : bool, 默认True
            是否保存图表
        """
        if self.processed_data is None:
            raise ValueError("请先调用load_and_preprocess_data()方法加载数据")

        if outcome_var not in self.outcome_vars:
            raise ValueError(f"结果变量'{outcome_var}'不在指定的结果变量列表中")

        # 创建数据副本
        df = self.processed_data.copy()

        # 1. 处理时间变量，确保正确排序
        # 尝试将时间变量转换为datetime格式
        if pd.api.types.is_numeric_dtype(self.data[self.time_var]):
            # 数值型时间
            df['time_for_plot'] = df[self.time_var]
            is_datetime = False
        else:
            try:
                # 尝试转换为datetime
                time_values = pd.to_datetime(df[self.time_var])
                df['time_for_plot'] = time_values
                is_datetime = True
            except:
                # 如果转换失败，保持原样
                df['time_for_plot'] = df[self.time_var]
                is_datetime = False

        # 2. 计算各时间点的组别均值
        # 按处理后的时间进行排序和分组
        df_sorted = df.sort_values('time_for_plot')

        # 计算均值
        trend_data = df_sorted.groupby(['time_for_plot', '_treated_group'])[outcome_var].mean().reset_index()
        trend_data = trend_data.rename(columns={'_treated_group': 'Treatment_Group', outcome_var: 'Mean_Outcome'})

        # 分离处理组和对照组
        treated_trend = trend_data[trend_data['Treatment_Group'] == 1]
        control_trend = trend_data[trend_data['Treatment_Group'] == 0]

        # 3. 确定处理开始的位置
        # 处理treatment_start的格式
        try:
            if is_datetime:
                # 如果时间变量是datetime格式
                treatment_start_plot = pd.to_datetime(self.treatment_start)
            else:
                # 尝试将treatment_start转换为与时间变量相同的格式
                # 先尝试数值转换
                try:
                    treatment_start_plot = float(self.treatment_start)
                except:
                    # 如果失败，保持字符串格式
                    treatment_start_plot = self.treatment_start
        except:
            # 如果转换失败，使用原始值
            treatment_start_plot = self.treatment_start

        # 4. 创建图表
        fig, ax = plt.subplots(figsize=(12, 6))

        # 5. 绘制趋势线
        # 处理组趋势
        if not treated_trend.empty:
            ax.plot(treated_trend['time_for_plot'], treated_trend['Mean_Outcome'],
                    'b-', linewidth=2.5, marker='^', markersize=7, label='处理组', zorder=3)

        # 对照组趋势
        if not control_trend.empty:
            ax.plot(control_trend['time_for_plot'], control_trend['Mean_Outcome'],
                    'r-', linewidth=2.5, marker='s', markersize=7, label='对照组', zorder=2)

        # 6. 添加处理时间线
        try:
            # 尝试在时间轴上定位处理开始位置
            if is_datetime:
                # datetime格式：直接使用datetime值
                ax.axvline(x=treatment_start_plot, color='gray', linestyle='--',
                           linewidth=2, alpha=0.7, label='处理开始', zorder=1)
            else:
                # 数值或字符串格式：找到对应的位置
                # 获取所有唯一的时间点
                unique_times = sorted(df_sorted['time_for_plot'].unique())
                # 尝试找到treatment_start在时间序列中的位置
                if treatment_start_plot in unique_times:
                    start_position = treatment_start_plot
                else:
                    # 如果找不到精确匹配，尝试找到最接近的时间点
                    # 对于数值时间
                    if isinstance(treatment_start_plot, (int, float)):
                        # 找到最接近的数值
                        start_position = min(unique_times, key=lambda x: abs(x - treatment_start_plot))
                    else:
                        # 对于字符串时间，尝试模糊匹配
                        # 将treatment_start_plot转换为字符串进行比较
                        treatment_str = str(treatment_start_plot)
                        # 尝试找到包含该字符串的时间点
                        matching_times = [t for t in unique_times if treatment_str in str(t)]
                        if matching_times:
                            start_position = matching_times[0]
                        else:
                            # 如果还是找不到，使用第一个时间点
                            start_position = unique_times[0] if unique_times else 0

                ax.axvline(x=start_position, color='gray', linestyle='--',
                           linewidth=2, alpha=0.7, label='处理开始', zorder=2)
        except Exception as e:
            print(f"警告: 无法绘制处理开始线: {e}")

        # 7. 设置图表属性
        display_name = metric_name if metric_name else outcome_var
        ax.set_xlabel(f'时间 ({self.time_var})', fontsize=12)
        ax.set_ylabel(f'{display_name}均值', fontsize=12)
        ax.set_title(f'{display_name} - 处理组 vs 对照组趋势', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3, zorder=1)

        # 8. 自适应调整横坐标标签
        # 获取所有时间点
        all_times = sorted(trend_data['time_for_plot'].unique())
        n_times = len(all_times)

        if is_datetime:
            # 对于datetime格式，使用matplotlib的日期格式化
            from matplotlib import dates as mdates

            # 根据时间点的数量选择合适的刻度间隔
            if n_times <= 10:
                # 少于10个时间点，显示所有
                ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            elif n_times <= 30:
                # 10-30个时间点，每3天显示一个标签
                ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            else:
                # 超过30个时间点，每周显示一个标签
                ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))

            # 旋转日期标签避免重叠
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        else:
            # 对于非datetime格式，根据时间点数量调整标签密度
            if n_times <= 15:
                # 少于15个时间点，显示所有
                ax.set_xticks(all_times)
                # 将时间值转换为字符串标签
                time_labels = [str(t) for t in all_times]
                ax.set_xticklabels(time_labels, rotation=45, ha='right')
            else:
                # 超过15个时间点，自适应调整
                # 计算合适的步长（大约显示10-15个标签）
                step = max(1, n_times // 10)
                selected_indices = range(0, n_times, step)
                selected_times = [all_times[i] for i in selected_indices]
                ax.set_xticks(selected_times)
                # 将时间值转换为字符串标签
                time_labels = [str(t) for t in selected_times]
                ax.set_xticklabels(time_labels, rotation=45, ha='right')

        plt.tight_layout()

        if save_fig:
            fig_path = os.path.join(self.results_dir, f'Trend_{display_name}.png')
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"趋势图已保存至: {fig_path}")

        plt.show()
        return fig, ax

    def plot_ratio_trends(self, metric_name, nume, deno, save_fig=True):
        """
        绘制复合指标（比率）的处理组 vs 对照组时间趋势图

        参数:
        ----------
        metric_name : str
            指标名称
        nume : str
            分子列名
        deno : str
            分母列名
        save_fig : bool, 默认True
            是否保存图表
        """
        if self.processed_data is None:
            raise ValueError("请先调用load_and_preprocess_data()方法加载数据")

        df = self.processed_data.copy()

        # 处理时间变量
        if pd.api.types.is_numeric_dtype(df[self.time_var]):
            df['time_for_plot'] = df[self.time_var]
            is_datetime = False
        else:
            try:
                time_values = pd.to_datetime(df[self.time_var])
                df['time_for_plot'] = time_values
                is_datetime = True
            except:
                df['time_for_plot'] = df[self.time_var]
                is_datetime = False

        df_sorted = df.sort_values('time_for_plot')

        # 按时期和组别计算 ratio-of-sums
        trend_data = df_sorted.groupby(['time_for_plot', '_treated_group']).apply(
            lambda g: g[nume].sum() / g[deno].sum(), include_groups=False
        ).reset_index()
        trend_data.columns = ['time_for_plot', 'Treatment_Group', 'Ratio']

        treated_trend = trend_data[trend_data['Treatment_Group'] == 1]
        control_trend = trend_data[trend_data['Treatment_Group'] == 0]

        # 处理开始时间
        try:
            if is_datetime:
                treatment_start_plot = pd.to_datetime(self.treatment_start)
            else:
                try:
                    treatment_start_plot = float(self.treatment_start)
                except:
                    treatment_start_plot = self.treatment_start
        except:
            treatment_start_plot = self.treatment_start

        # 绘图
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(treated_trend['time_for_plot'], treated_trend['Ratio'],
                'o-', color='blue', label='处理组', linewidth=1.5, markersize=4)
        ax.plot(control_trend['time_for_plot'], control_trend['Ratio'],
                's-', color='red', label='对照组', linewidth=1.5, markersize=4)

        ax.axvline(x=treatment_start_plot, color='gray', linestyle='--',
                   alpha=0.7, linewidth=1.5, label='处理开始')

        ax.set_xlabel(f'时间 ({self.time_var})', fontsize=12)
        ax.set_ylabel(f'{metric_name}均值 (平均比率)', fontsize=12)
        ax.set_title(f'{metric_name} - 处理组 vs 对照组趋势', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)

        # 自适应调整横坐标标签（与原子指标一致）
        all_times = sorted(trend_data['time_for_plot'].unique())
        n_times = len(all_times)

        if is_datetime:
            from matplotlib import dates as mdates
            if n_times <= 10:
                ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            elif n_times <= 30:
                ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            else:
                ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        else:
            if n_times <= 15:
                ax.set_xticks(all_times)
                time_labels = [str(t) for t in all_times]
                ax.set_xticklabels(time_labels, rotation=45, ha='right')
            else:
                step = max(1, n_times // 10)
                selected_indices = range(0, n_times, step)
                selected_times = [all_times[i] for i in selected_indices]
                ax.set_xticks(selected_times)
                time_labels = [str(t) for t in selected_times]
                ax.set_xticklabels(time_labels, rotation=45, ha='right')

        if save_fig:
            fig_path = os.path.join(self.results_dir, f'Trend_{metric_name}.png')
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"趋势图已保存至: {fig_path}")

        plt.close(fig)
        return fig, ax

    def estimate_twfe(self, outcome_var):
        """
        使用TWFE模型估计ATT

        参数:
        ----------
        outcome_var : str
            结果变量名

        返回:
        ----------
        dict: 包含估计结果和模型的字典
        """
        if self.processed_data is None:
            raise ValueError("请先调用load_and_preprocess_data()方法加载数据")

        if outcome_var not in self.outcome_vars:
            raise ValueError(f"结果变量'{outcome_var}'不在指定的结果变量列表中")

        print(f"\n正在进行TWFE估计: {outcome_var}")
        print("=" * 50)

        # 准备数据副本
        df = self.processed_data.copy()

        # 缺失值显式提示：pyfixest会对含缺失的行做列表删除（静默），此处非静默报告
        model_vars = [outcome_var] + [c for c in self.numeric_covariates + self.categorical_covariates if c in df.columns]
        na_rows = int(df[model_vars].isna().any(axis=1).sum())
        if na_rows > 0:
            print(f"⚠️ 警告: 原子指标'{outcome_var}': {na_rows}行（共{len(df)}行）因模型变量存在缺失，"
                  f"将在TWFE回归中被列表删除。仅当缺失机制为MCAR或仅依赖于模型已含变量（MAR）时，"
                  f"ATT估计仍相合（损失效率）；若缺失与结果误差相关（MNAR），估计不可信，"
                  f"建议先在数据审查阶段处理缺失值")

        # 构建回归公式
        # 构建解释变量公式部分
        formula_parts = ['Treat_Post']

        # 添加协变量
        for cov in self.numeric_covariates:
            if cov in df.columns:
                formula_parts.append(f'{cov}')

        for cov in self.categorical_covariates:
            if cov in df.columns:
                formula_parts.append(f'C({cov})')

        # 合并所有公式部分
        if formula_parts:
            rhs_formula = ' + '.join(formula_parts)
            # 使用PyFixest的固定效应语法
            formula = f'{outcome_var} ~ 1 + {rhs_formula} | {self.unit_id} + {self.time_var}'
        else:
            # 使用PyFixest的固定效应语法
            formula = f'{outcome_var} ~ 1 + Treat_Post | {self.unit_id} + {self.time_var}'

        print(f"回归公式: {formula}")

        # 为PanelOLS准备数据
        # 统一时间格式
        if pd.api.types.is_numeric_dtype(self.data[self.time_var]):
            # 数值型时间
            time_values = self.data[self.time_var]
        else:
            # 尝试转换为datetime
            try:
                time_values = pd.to_datetime(self.data[self.time_var])
            except:
                # 如果无法转换，使用分类编码
                unique_times = sorted(self.data[self.time_var].unique())
                time_mapping = {t: i for i, t in enumerate(unique_times)}
                time_values = self.data[self.time_var].map(time_mapping)
        # 设置面板数据结构
        df_panel = df.copy()
        df_panel[self.time_var] = time_values
        # 确保索引是唯一的
        if df_panel.duplicated(subset=[self.unit_id, self.time_var]).any():
            print("警告: 存在重复的单元-时间组合，将自动去重")
            df_panel = df_panel.drop_duplicates(subset=[self.unit_id, self.time_var], keep='first')

        # # 设置面板数据索引
        # df_panel = df_panel.set_index([self.unit_id, self.time_var])
        # df_panel.sort_index(inplace=True)
        # # 确保索引是唯一的
        # if not df_panel.index.is_unique:
        #     raise ValueError("索引不唯一，无法进行面板回归")

        # 执行TWFE回归，使用PyFixest的feols
        try:
            # 使用PyFixest的feols
            model = feols(
                fml=formula,
                data=df_panel,
                vcov={"CRV1": self.unit_id}  # 聚类稳健标准误，按单元聚类
            )
            result = model
        except Exception as e:
            print(f"PyFixest回归失败: {e}")
            raise ValueError("PyFixest回归失败，请检查数据格式或安装PyFixest")

        # 提取ATT估计结果
        try:
            # 从PyFixest结果中提取
            tidy_results = result.tidy()
            att_coef = tidy_results.loc['Treat_Post', 'Estimate']
            att_se = tidy_results.loc['Treat_Post', 'Std. Error']
            att_p = tidy_results.loc['Treat_Post', 'Pr(>|t|)']
            att_sig = att_p < 0.05

            # 计算相对变化
            treated_post_mean = df[(df['Treat_Post'] == 1)][outcome_var].mean()
            relative_change = 100 * att_coef / (treated_post_mean - att_coef) if (treated_post_mean - att_coef) != 0 else np.nan

            # 输出结果
            print(f"ATT估计值: {att_coef:.4f}")
            print(f"稳健标准误: {att_se:.4f}")
            print(f"P值: {att_p:.4f}")
            print(f"5%水平下显著: {'是' if att_sig else '否'}")
            print(f"相对变化: {relative_change:.2f}%")

            result_dict = {
                'outcome_var': outcome_var,
                'att_coef': att_coef,
                'att_se': att_se,
                'att_p': att_p,
                'att_sig': att_sig,
                'relative_change': relative_change,
                'att_ci_lower': att_coef - stats.norm.ppf(0.975) * att_se,
                'att_ci_upper': att_coef + stats.norm.ppf(0.975) * att_se,
                'model': result,
                'formula': formula
            }

            self.models[outcome_var] = result
            return result_dict
        except Exception as e:
            print(f"提取结果失败: {e}")
            raise ValueError("结果提取失败，请检查PyFixest输出格式")

    def estimate_ratio_did(self, metric_name):
        """
        使用 Ratio-of-Sums DID 估计复合指标的 ATT（不依赖 TWFE 模型）

        参数:
        ----------
        metric_name : str
            指标名称（在 metric_info 中定义）

        返回:
        ----------
        dict: 包含估计结果的字典
        """
        if metric_name not in self._composite_metrics:
            raise ValueError(f"指标'{metric_name}'不是复合指标")

        # 复合指标不支持协变量
        if self.numeric_covariates or self.categorical_covariates:
            print("注意: 复合指标的 Ratio-DID 评估暂不支持协变量，将忽略协变量")

        nume, deno = self._composite_metrics[metric_name]
        df = self.processed_data.copy()

        # 单元格级缺失显式检查：缺失会使分子/分母加总产生偏差、标准误被NaN污染，
        # Ratio-DID的ATT估计及标准误均不可用，因此显式报错而非静默产出结果
        na_counts = df[[nume, deno]].isna().sum()
        if na_counts.any():
            raise ValueError(
                f"复合指标'{metric_name}'的分子'{nume}'或分母'{deno}'存在单元格级缺失"
                f"（{nume}: {na_counts[nume]}个, {deno}: {na_counts[deno]}个）。"
                f"缺失会导致Ratio-DID的ATT点估计偏差且标准误不可用，"
                f"请先在数据审查阶段处理缺失值（线性插值/剔除单元/剔除时期等）后重新运行")

        # 获取所有唯一时期
        pre_periods = sorted(df[df['rel_time'] < 0][self.time_var].unique())
        post_periods = sorted(df[df['rel_time'] >= 0][self.time_var].unique())
        all_periods = pre_periods + post_periods

        t_units = df[df['_treated_group'] == 1]
        c_units = df[df['_treated_group'] == 0]

        # 按时期计算 per-period ratio-of-sums
        def per_period_ratios(group_df, group_label):
            ratios = {}
            for p in all_periods:
                pd_ = group_df[group_df[self.time_var] == p]
                z_sum = pd_[deno].sum()
                if len(pd_) == 0 or z_sum == 0:
                    raise ValueError(
                        f"复合指标'{metric_name}': {group_label}在时期 {p} 无数据或分母'{deno}'之和为 0，"
                        f"比率型指标无定义，请检查数据质量或调整 AA/AB 期范围")
                ratios[p] = pd_[nume].sum() / z_sum
            return ratios

        t_ratios = per_period_ratios(t_units, '处理组')
        c_ratios = per_period_ratios(c_units, '对照组')

        # 组内 pre/post 均值
        t_pre_avg = np.mean([t_ratios[p] for p in pre_periods])
        t_post_avg = np.mean([t_ratios[p] for p in post_periods])
        c_pre_avg = np.mean([c_ratios[p] for p in pre_periods])
        c_post_avg = np.mean([c_ratios[p] for p in post_periods])

        att = (t_post_avg - t_pre_avg) - (c_post_avg - c_pre_avg)

        # 相对变化（以处理组事后反事实为基准，与 TWFE 一致）
        counterfactual = t_post_avg - att
        rel_change = att / counterfactual * 100 if counterfactual != 0 else 0

        # ---- Delta Method 标准误 ----
        # 基于 Influence Function 的 Delta Method 标准误（支持非平衡面板）
        def compute_influence(group_df, is_treatment):
            """逐单元计算 influence function，自动处理非平衡面板。

            线性化 R_p = sum(x_i)/sum(z_i)：
              IF_i = sum_p w_p * (x_ip - R_p * z_ip) / Z_p
            其中 w_p = ±1/|periods|，符号由 pre/post 和 treatment/control 决定。
            """
            units_in_group = sorted(group_df[self.unit_id].unique())

            # 预计算各期聚合量
            period_info = {}
            for p in all_periods:
                pd_p = group_df[group_df[self.time_var] == p]
                if len(pd_p) == 0:
                    period_info[p] = {'X': 0, 'Z': 0, 'R': 0, 'data': None}
                    continue
                z_sum = pd_p[deno].sum()
                if z_sum == 0:
                    raise ValueError(
                        f"复合指标'{metric_name}': 时期 {p} 分母'{deno}'之和为 0，无法计算渐近标准误")
                period_info[p] = {
                    'X': pd_p[nume].sum(),
                    'Z': z_sum,
                    'R': pd_p[nume].sum() / z_sum,
                    'data': pd_p.set_index(self.unit_id)
                }

            # 各期权重
            weights = {}
            for p in all_periods:
                is_pre = p in pre_periods
                sign = -1 if is_pre else 1
                denom = len(pre_periods) if is_pre else len(post_periods)
                if not is_treatment:
                    sign = -sign
                weights[p] = sign / denom

            # 逐单元计算 influence
            influences = []
            for u in units_in_group:
                total = 0.0
                for p in all_periods:
                    info = period_info[p]
                    if info['data'] is not None and u in info['data'].index:
                        w = weights[p]
                        x_iu = info['data'].loc[u, nume]
                        z_iu = info['data'].loc[u, deno]
                        total += w * (x_iu - info['R'] * z_iu) / info['Z']
                influences.append(total)

            return np.array(influences)

        infl_t = compute_influence(t_units, is_treatment=True)
        infl_c = compute_influence(c_units, is_treatment=False)

        n_t = len(infl_t)
        n_c = len(infl_c)

        var_t = np.var(infl_t, ddof=1) * n_t if n_t > 1 else 0
        var_c = np.var(infl_c, ddof=1) * n_c if n_c > 1 else 0
        var_att = var_t + var_c
        se = np.sqrt(var_att)
        z_stat = att / se if se > 0 else 0
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        is_sig = p_value < 0.05

        print(f"\nATT估计值: {att:.4f}")
        print(f"渐近标准误(Delta method): {se:.4f}")
        print(f"P值: {p_value:.4f}")
        print(f"5%水平下显著: {'是' if is_sig else '否'}")
        print(f"相对变化: {rel_change:.2f}%")

        return {
            'att_coef': att,
            'att_se': se,
            'att_p': p_value,
            'att_sig': is_sig,
            'relative_change': rel_change,
            'att_ci_lower': att - stats.norm.ppf(0.975) * se,
            'att_ci_upper': att + stats.norm.ppf(0.975) * se,
            'n_treated': n_t,
            'n_control': n_c,
            'formula': f'Ratio-DID: {nume}/{deno}'
        }

    def event_study_analysis(self, outcome_var, metric_name=None, save_fig=True):
        """
        进行事件研究分析

        参数:
        ----------
        outcome_var : str
            结果变量名
        save_fig : bool, 默认True
            是否保存图表

        返回:
        ----------
        dict: 事件研究结果
        """
        if self.processed_data is None:
            raise ValueError("请先调用load_and_preprocess_data()方法加载数据")

        if outcome_var not in self.outcome_vars:
            raise ValueError(f"结果变量'{outcome_var}'不在指定的结果变量列表中")

        print(f"\n正在进行事件研究分析: {outcome_var}")
        print("=" * 50)

        df = self.processed_data.copy()

        # 获取所有相对时间（排除基期-1）
        rel_times = sorted([t for t in df['rel_time'].unique() if t != -1])

        # 创建事件研究交互项
        interaction_terms = []
        time_mapping = {}  # 存储变量名到原始相对时间的映射

        for t in rel_times:
            # 创建合法的变量名：负的相对时间用"pre"前缀，正的用"post"前缀
            if t < -1:
                # 处理前时期（除基期-1外）
                term_name = f'pre{abs(t)}'
            elif t == -1:
                # 跳过基期（在回归中作为参照组）
                continue
            elif t == 0:
                term_name = 'post0'
            else:
                term_name = f'post{t}'

            df[term_name] = (df['rel_time'] == t).astype(int) * df['_treated_group']
            interaction_terms.append(term_name)
            time_mapping[term_name] = t

        # 构建回归公式
        rel_time_terms = ' + '.join(interaction_terms)
        formula_parts = [f'{rel_time_terms}']
        # 添加协变量
        for cov in self.numeric_covariates:
            if cov in df.columns:
                formula_parts.append(f'{cov}')
        for cov in self.categorical_covariates:
            if cov in df.columns:
                formula_parts.append(f'C({cov})')
        # 合并所有公式部分
        if formula_parts:
            rhs_formula = ' + '.join(formula_parts)
            # 使用PyFixest的固定效应语法
            formula = f'{outcome_var} ~ 1 + {rhs_formula} | {self.unit_id} + {self.time_var}'
        else:
            # 使用PyFixest的固定效应语法
            formula = f'{outcome_var} ~ 1 + {rel_time_terms} | {self.unit_id} + {self.time_var}'

        print(f"回归公式: {formula}")

        # 为PanelOLS准备数据
        # 统一时间格式
        if pd.api.types.is_numeric_dtype(self.data[self.time_var]):
            # 数值型时间
            time_values = self.data[self.time_var]
        else:
            # 尝试转换为datetime
            try:
                time_values = pd.to_datetime(self.data[self.time_var])
            except:
                # 如果无法转换，使用分类编码
                unique_times = sorted(self.data[self.time_var].unique())
                time_mapping = {t: i for i, t in enumerate(unique_times)}
                time_values = self.data[self.time_var].map(time_mapping)
        # 设置面板数据结构
        df_panel = df.copy()
        df_panel[self.time_var] = time_values
        # 确保索引是唯一的
        if df_panel.duplicated(subset=[self.unit_id, self.time_var]).any():
            print("警告: 存在重复的单元-时间组合，将自动去重")
            df_panel = df_panel.drop_duplicates(subset=[self.unit_id, self.time_var], keep='first')

        # # 设置面板数据索引
        # df_panel = df_panel.set_index([self.unit_id, self.time_var])
        # df_panel.sort_index(inplace=True)
        # # 确保索引是唯一的
        # if not df_panel.index.is_unique:
        #     raise ValueError("索引不唯一，无法进行面板回归")

        # 执行事件研究回归，使用PyFixest的feols
        try:
            # 使用PyFixest的feols
            es_model = feols(
                fml=formula,
                data=df_panel,
                vcov={"CRV1": self.unit_id}  # 聚类稳健标准误，按单元聚类
            )
            result = es_model
        except Exception as e:
            print(f"PyFixest回归失败: {e}")
            raise ValueError("PyFixest回归失败，请检查数据格式或安装PyFixest")

        # 提取事件研究系数
        es_results = []

        # 添加基期（-1期）
        es_results.append({
            'rel_time': -1,
            'coef': 0.0,
            'se': 0.0,
            'ci_lower': 0.0,
            'ci_upper': 0.0,
            'term_name': 'base_period'
        })

        # 提取其他时期的系数
        try:
            tidy_results = result.tidy()
            for term_name, t in time_mapping.items():
                if term_name in tidy_results.index:
                    coef = tidy_results.loc[term_name, 'Estimate']
                    se = tidy_results.loc[term_name, 'Std. Error']
                    ci_lower = tidy_results.loc[term_name, '2.5%']
                    ci_upper = tidy_results.loc[term_name, '97.5%']

                    es_results.append({
                        'rel_time': t,
                        'coef': coef,
                        'se': se,
                        'ci_lower': ci_lower,
                        'ci_upper': ci_upper,
                        'term_name': term_name
                    })
        except Exception as e:
            print(f"提取事件研究系数失败: {e}")
            raise ValueError("事件研究系数提取失败，请检查PyFixest输出格式")

        es_results_df = pd.DataFrame(es_results).sort_values('rel_time').reset_index(drop=True)

        # 事前趋势联合检验
        pre_treatment_terms = [term_name for term_name, t in time_mapping.items() if t < 0]
        joint_f_test = None
        joint_f_pvalue = None
        sum_pre_coefs = None
        sum_pre_se = None
        sum_pre_pvalue = None

        if len(pre_treatment_terms) > 0:
            # 事前系数联合为0的Wald检验（使用pyfixest原生wald_test）
            pre_terms_in_model = [term for term in pre_treatment_terms if term in result.coef().index]
            if pre_terms_in_model:
                all_coef_names = result.coef().index.tolist()
                k = len(pre_terms_in_model)
                R = np.zeros((k, len(all_coef_names)))
                for i, term in enumerate(pre_terms_in_model):
                    R[i, all_coef_names.index(term)] = 1.0
                try:
                    wald_result = result.wald_test(R=R, q=None)
                    # pyfixest 0.60 返回 pd.Series({'statistic': ..., 'pvalue': ...})
                    wald_dict = dict(wald_result) if hasattr(wald_result, 'items') else wald_result
                    wald_stat = wald_dict.get('statistic', wald_dict.get('stat', float('nan')))
                    joint_f_pvalue = wald_dict.get('pvalue', wald_dict.get('p_value', float('nan')))
                    print(f"事前系数联合检验Wald统计量: {wald_stat:.4f} (自由度={k})")
                    print(f"事前系数联合检验P值: {joint_f_pvalue:.4f}")
                except Exception as e:
                    print(f"警告: 事前系数联合检验失败: {e}")

            # 事前系数之和检验
            try:
                # 获取事前系数的协方差矩阵
                pre_params = [result.coef().loc[term] for term in pre_treatment_terms if term in result.coef().index]
                pre_terms_in_model = [term for term in pre_treatment_terms if term in result.coef().index]

                if pre_params and len(pre_terms_in_model) > 0:
                    # 获取协方差矩阵
                    # 使用与模型拟合相同的标准误类型
                    cov_matrix_obj = result.vcov({"CRV1": self.unit_id})
                    # cov_matrix_obj._vcov 是 numpy 数组
                    cov_matrix_array = cov_matrix_obj._vcov

                    # 获取所有系数的名称
                    all_coef_names = result.coef().index.tolist()

                    # 找到事前项在系数列表中的索引位置
                    pre_indices = [all_coef_names.index(term) for term in pre_terms_in_model]

                    # 提取子矩阵 - 使用 numpy 的 ix_ 函数创建索引
                    pre_cov = cov_matrix_array[np.ix_(pre_indices, pre_indices)]

                    # 计算系数之和及其标准误
                    sum_pre_coefs = sum(pre_params)

                    # 系数之和的方差是：1' * Cov * 1，其中1是全1向量
                    ones = np.ones(len(pre_params))
                    var_sum = np.dot(ones.T, np.dot(pre_cov, ones))
                    sum_pre_se = np.sqrt(var_sum)

                    # 计算t统计量和p值
                    if sum_pre_se > 0:
                        t_stat = sum_pre_coefs / sum_pre_se
                        # 使用正态分布近似
                        sum_pre_pvalue = 2 * (1 - stats.norm.cdf(abs(t_stat)))
                        print(f"事前系数之和: {sum_pre_coefs:.4f}")
                        print(f"事前系数之和标准误: {sum_pre_se:.4f}")
                        print(f"事前系数之和检验P值: {sum_pre_pvalue:.4f}")
            except Exception as e:
                print(f"事前系数之和检验失败: {e}")
                raise ValueError("事前系数之和检验失败，请检查PyFixest输出格式")

        # 绘图
        fig = self._plot_event_study(es_results_df, outcome_var,
                                      joint_f_pvalue, sum_pre_pvalue, metric_name=metric_name, save_fig=save_fig)

        result_dict = {
            'outcome_var': outcome_var,
            'es_results': es_results_df,
            'es_model': result,
            'joint_f_pvalue': joint_f_pvalue,
            'sum_pre_coefs': sum_pre_coefs,
            'sum_pre_pvalue': sum_pre_pvalue,
            'figure': fig
        }

        self.event_study_results[outcome_var] = result_dict
        return result_dict

    def _plot_event_study(self, es_results, outcome_var, joint_f_pvalue, sum_pre_pvalue, metric_name=None, save_fig=True):
        """
        绘制事件研究图

        参数:
        ----------
        es_results : pandas.DataFrame
            事件研究结果
        outcome_var : str
            结果变量名
        joint_f_pvalue : float
            事前系数联合检验P值
        sum_pre_pvalue : float
            事前系数之和检验P值
        metric_name : str, 可选
            指标显示名称
        save_fig : bool
            是否保存图表

        返回:
        ----------
        matplotlib.figure.Figure: 图表对象
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        # 确保按相对时间排序
        es_results = es_results.sort_values('rel_time').reset_index(drop=True)

        # 分离处理前、基期和处理后
        pre_periods = es_results[es_results['rel_time'] < -1]  # 注意：-1是基期，<-1是更早的处理前时期
        base_period = es_results[es_results['rel_time'] == -1]
        post_periods = es_results[es_results['rel_time'] >= 0]  # 0及之后是处理后时期

        # 绘制所有点估计（包括基期）
        all_times = es_results['rel_time'].values
        all_coefs = es_results['coef'].values

        # 绘制连线
        ax.plot(all_times, all_coefs, 'o-', color='purple', linewidth=1.5, markersize=6, zorder=4)

        # 绘制置信区间
        for _, row in es_results.iterrows():
            if row['rel_time'] != -1 and not pd.isna(row['ci_lower']):
                # 误差棒垂直线
                ax.plot([row['rel_time'], row['rel_time']],
                       [row['ci_lower'], row['ci_upper']],
                       color='purple', linewidth=1.5, zorder=3)
                # 误差棒帽子
                ax.plot([row['rel_time'] - 0.1, row['rel_time'] + 0.1],
                       [row['ci_lower'], row['ci_lower']],
                       color='purple', linewidth=1.5, zorder=3)
                ax.plot([row['rel_time'] - 0.1, row['rel_time'] + 0.1],
                       [row['ci_upper'], row['ci_upper']],
                       color='purple', linewidth=1.5, zorder=3)

        # 基期点特殊标记（无误差棒）
        if not base_period.empty:
            ax.plot(base_period['rel_time'].values, base_period['coef'].values,
                   'o', color='purple', markersize=6, zorder=5)

        # 添加零线
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=1, zorder=1)

        # 添加处理时间线
        ax.axvline(x=-0.5, color='gray', linestyle='--', alpha=0.7,
                   linewidth=1.5, zorder=2)

        # 添加处理时期标记
        # ax.text(-0.5, ax.get_ylim()[0] + 0.05 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
        #         '处理开始', color='black', fontsize=10, ha='right', va='bottom')

        # 添加统计信息文本框
        stats_text = []

        if joint_f_pvalue is not None:
            stats_text.append(f'事前系数联合检验P值: {joint_f_pvalue:.4f}')
            if joint_f_pvalue > 0.1:
                stats_text.append('✓ 平行趋势通过')
            elif joint_f_pvalue > 0.05:
                stats_text.append('~ 边际显著')
            else:
                stats_text.append('✗ 平行趋势不通过')

        if stats_text:
            stats_str = '\n'.join(stats_text)
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.9)
            ax.text(0.02, 0.98, stats_str, transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', bbox=props, zorder=6)

        # 设置图表属性
        display_name = metric_name if metric_name else outcome_var
        ax.set_xlabel('相对时间（基期 = -1）', fontsize=12)
        ax.set_ylabel('处理效应估计值', fontsize=12)
        ax.set_title(f'{display_name} - 事件研究图示', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, zorder=0)

        # 设置x轴刻度
        all_times = sorted(es_results['rel_time'].unique())
        ax.set_xticks(all_times)

        plt.tight_layout()

        if save_fig:
            fig_path = os.path.join(self.results_dir, f'Event_Study_{display_name}.png')
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"事件研究图已保存至: {fig_path}")

        plt.show()
        return fig

    def event_study_ratio(self, metric_name, save_fig=True, bonferroni_correction=False):
        """
        复合指标的事件研究：逐期 2×2 DID vs 基期 -1

        平行趋势判定（默认）：逐期检验事前系数（α=0.05），统计显著异于 0 的事前期数，
        0 期显著 → 通过；x 期显著 → 存疑。

        参数:
        ----------
        metric_name : str
            指标名称
        save_fig : bool
            是否保存图表
        bonferroni_correction : bool, 可选
            是否对事前系数做 Bonferroni 多重检验修正并报告修正后 p 值（默认 False，
            仅作为备用接口；为 True 时按修正后阈值判定平行趋势）

        返回:
        ----------
        dict: 事件研究结果
        """
        if metric_name not in self._composite_metrics:
            raise ValueError(f"指标'{metric_name}'不是复合指标")

        nume, deno = self._composite_metrics[metric_name]
        df = self.processed_data.copy()

        # 获取所有相对时间，基期 -1
        rel_times = sorted(df['rel_time'].unique())
        base_time = -1

        # 对每个时期 t ≠ -1，计算 2×2 DID: (T_t - C_t) - (T_{-1} - C_{-1})
        def ratio_at_time(sub_df, t):
            d = sub_df[sub_df['rel_time'] == t]
            if len(d) == 0:
                return None
            z_sum = d[deno].sum()
            if z_sum == 0:
                raise ValueError(
                    f"复合指标'{metric_name}': 相对时期 {t} 分母'{deno}'之和为 0，比率型指标无定义")
            return d[nume].sum() / z_sum

        # 基期比值
        def did_2x2(t):
            """2×2 DID: (T_t - C_t) - (T_{-1} - C_{-1})"""
            t_t = ratio_at_time(df[df['_treated_group'] == 1], t)
            t_c = ratio_at_time(df[df['_treated_group'] == 0], t)
            b_t = ratio_at_time(df[df['_treated_group'] == 1], base_time)
            b_c = ratio_at_time(df[df['_treated_group'] == 0], base_time)
            if any(v is None for v in [t_t, t_c, b_t, b_c]):
                return None, None
            return (t_t - t_c) - (b_t - b_c), (t_t, t_c, b_t, b_c)

        # Delta method 方差：2×2 场景（仅两个时期 t 和 base_time）
        def var_2x2_did(t, group_df, is_treatment):
            """计算 2×2 DID 中该组的 influence function 向量（支持非平衡面板）。

            线性化 R_p = sum(x_i)/sum(z_i)：
              IF_i = sign * [(x_it - R_t*z_it)/Z_t - (x_ib - R_b*z_ib)/Z_b]
            其中 sign = +1 处理组, -1 对照组。
            返回 None 表示该期无可比数据；否则返回各单元 influence 的 numpy 数组。
            """
            g = group_df[group_df['rel_time'].isin([t, base_time])]
            if len(g) == 0:
                return None

            pd_t = g[g['rel_time'] == t]
            pd_b = g[g['rel_time'] == base_time]

            if len(pd_t) == 0 or len(pd_b) == 0:
                return None

            Z_t = pd_t[deno].sum()
            Z_b = pd_b[deno].sum()
            if Z_t == 0 or Z_b == 0:
                raise ValueError(
                    f"复合指标'{metric_name}': 相对时期 {t} 或 {base_time} 分母'{deno}'之和为 0，无法计算渐近标准误")
            R_t = pd_t[nume].sum() / Z_t
            R_b = pd_b[nume].sum() / Z_b

            pd_t_idx = pd_t.set_index(self.unit_id)
            pd_b_idx = pd_b.set_index(self.unit_id)

            # 处理组: IF_i = + [(x_it - R_t*z_it)/Z_t - (x_ib - R_b*z_ib)/Z_b]
            # 对照组: 全部取反
            sign = 1.0 if is_treatment else -1.0

            all_units = sorted(set(pd_t[self.unit_id].unique()) | set(pd_b[self.unit_id].unique()))

            influences = []
            for u in all_units:
                contrib = 0.0
                if u in pd_t_idx.index:
                    contrib += (pd_t_idx.loc[u, nume] - R_t * pd_t_idx.loc[u, deno]) / Z_t
                if u in pd_b_idx.index:
                    contrib -= (pd_b_idx.loc[u, nume] - R_b * pd_b_idx.loc[u, deno]) / Z_b
                influences.append(sign * contrib)

            return np.array(influences)

        # 收集所有时期的结果
        es_rows = []
        pre_pvalues = []

        for t in rel_times:
            if t == base_time:
                es_rows.append({'rel_time': t, 'coef': 0.0, 'se': 0.0, 'p_value': 1.0, 'ci_lower': 0.0, 'ci_upper': 0.0})
                continue

            # 计算 DID 点估计
            did_val, ratios = did_2x2(t)
            if did_val is None:
                continue

            # 分别计算两组的方差
            t_units = df[df['_treated_group'] == 1]
            c_units = df[df['_treated_group'] == 0]

            infl_t = var_2x2_did(t, t_units, is_treatment=True)
            infl_c = var_2x2_did(t, c_units, is_treatment=False)

            if infl_t is None or infl_c is None:
                continue

            nt = len(t_units[self.unit_id].unique())
            nc = len(c_units[self.unit_id].unique())

            # 补齐：未在 t 或 base 期出现的单元 IF=0（处理非平衡面板）
            if len(infl_t) < nt:
                padded = np.zeros(nt)
                padded[:len(infl_t)] = infl_t
                infl_t = padded
            if len(infl_c) < nc:
                padded = np.zeros(nc)
                padded[:len(infl_c)] = infl_c
                infl_c = padded

            var_t = np.var(infl_t, ddof=1) * nt if nt > 1 else 0
            var_c = np.var(infl_c, ddof=1) * nc if nc > 1 else 0
            se = np.sqrt(max(var_t + var_c, 1e-10))
            z = did_val / se if se > 0 else 0
            p = 2 * (1 - stats.norm.cdf(abs(z)))
            ci_lower = did_val - stats.norm.ppf(0.975) * se
            ci_upper = did_val + stats.norm.ppf(0.975) * se

            es_rows.append({
                'rel_time': t,
                'coef': did_val,
                'se': se,
                'p_value': p,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper
            })

            if t < base_time:  # pre-period
                pre_pvalues.append(p)

        es_df = pd.DataFrame(es_rows).sort_values('rel_time')

        # 平行趋势判定：仅对事前时期
        n_pre_tests = len(pre_pvalues)
        n_pre_sig = sum(1 for p in pre_pvalues if p < 0.05)
        corrected_p = None

        if bonferroni_correction and n_pre_tests > 0:
            # 可选功能：Bonferroni 多重检验修正（默认关闭）
            bonf_threshold = 0.05 / n_pre_tests
            any_pre_sig = any(p < bonf_threshold for p in pre_pvalues)
            parallel_trend = not any_pre_sig
            min_pre_p = min(pre_pvalues)
            corrected_p = min(min_pre_p * n_pre_tests, 1.0)
            pt_status = "通过" if parallel_trend else "不通过"
            print(f"\n事前系数个数: {n_pre_tests}")
            print(f"Bonferroni 修正")
            print(f"Bonferroni 阈值: {bonf_threshold:.4f}")
            print(f"最小事前 p 值: {min_pre_p:.4f}")
            print(f"修正后 p 值: {corrected_p:.4f}")
            print(f"平行趋势: {pt_status}")
        else:
            parallel_trend = (n_pre_sig == 0)
            pt_status = "通过" if n_pre_sig == 0 else f"存疑，事前有{n_pre_sig}期显著"
            print(f"\n事前系数个数: {n_pre_tests}")
            print(f"事前显著期数 (α=0.05): {n_pre_sig}")
            print(f"平行趋势: {pt_status}")

        # 绘制事件研究图
        if save_fig:
            self._plot_event_study_ratio(es_df, metric_name, parallel_trend, pt_status,
                                         corrected_p=corrected_p, save_fig=True)

        result_dict = {
            'outcome_var': metric_name,
            'es_results': es_df,
            'parallel_trend': parallel_trend,
            'parallel_trend_status': pt_status,
            'n_pre_sig': n_pre_sig,
            'corrected_p_value': corrected_p,
            'n_pre_tests': n_pre_tests
        }
        self.event_study_results[metric_name] = result_dict
        return result_dict

    def _plot_event_study_ratio(self, es_results, metric_name, parallel_trend, pt_status, corrected_p=None, save_fig=True):
        """绘制复合指标的事件研究图"""
        fig, ax = plt.subplots(figsize=(10, 6))

        es_results = es_results.sort_values('rel_time').reset_index(drop=True)
        pre = es_results[es_results['rel_time'] < -1]
        post = es_results[es_results['rel_time'] >= 0]

        all_times = es_results['rel_time'].values
        all_coefs = es_results['coef'].values

        ax.plot(all_times, all_coefs, 'o-', color='purple', linewidth=1.5, markersize=6, zorder=4)

        for _, row in es_results.iterrows():
            if row['rel_time'] != -1 and not pd.isna(row.get('ci_lower')):
                ax.plot([row['rel_time'], row['rel_time']],
                       [row['ci_lower'], row['ci_upper']],
                       color='purple', linewidth=1.5, zorder=3)
                ax.plot([row['rel_time'] - 0.1, row['rel_time'] + 0.1],
                       [row['ci_lower'], row['ci_lower']],
                       color='purple', linewidth=1.5, zorder=3)
                ax.plot([row['rel_time'] - 0.1, row['rel_time'] + 0.1],
                       [row['ci_upper'], row['ci_upper']],
                       color='purple', linewidth=1.5, zorder=3)

        base = es_results[es_results['rel_time'] == -1]
        if not base.empty:
            ax.plot(base['rel_time'].values, base['coef'].values,
                   'o', color='purple', markersize=6, zorder=5)

        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=1, zorder=1)
        ax.axvline(x=-0.5, color='gray', linestyle='--', alpha=0.7, linewidth=1.5, zorder=2)

        # 添加平行趋势标注（仅开启 Bonferroni 修正时才展示修正后 P 值）
        stats_text = []
        if corrected_p is not None:
            stats_text.append(f'Bonferroni修正后P值: {corrected_p:.4f}')
        stats_text.append(f'✓ 平行趋势{pt_status}' if parallel_trend else f'✗ 平行趋势{pt_status}')
        stats_str = '\n'.join(stats_text)
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.9)
        ax.text(0.02, 0.98, stats_str, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=props, zorder=6)

        ax.set_xlabel('相对时间（基期 = -1）', fontsize=12)
        ax.set_ylabel('处理效应估计值', fontsize=12)
        ax.set_title(f'{metric_name} - 比率 DID 事件研究图示', fontsize=14, fontweight='bold')

        if save_fig:
            fig_path = os.path.join(self.results_dir, f'Event_Study_{metric_name}.png')
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"事件研究图已保存至: {fig_path}")

        plt.close(fig)
        return fig

    @staticmethod
    def _check_parallel_trend(es_result):
        """判断平行趋势是否通过（联合检验p值 > 0.1）。"""
        joint_p = es_result.get('joint_f_pvalue')
        return joint_p is not None and joint_p > 0.1

    def run_full_analysis(self):
        """
        运行完整的DID分析流程
        """
        print("=" * 60)
        print("开始DID分析流程")
        print("=" * 60)

        # 确保输出目录存在
        os.makedirs(self.results_dir, exist_ok=True)

        # 1. 加载和预处理数据
        self.load_and_preprocess_data()

        # 2. 对每个评估指标进行分析
        all_results = []

        for metric in self.metric_info:
            metric_name = metric.get('name', '')
            metric_type = metric.get('type', '原子指标')
            field = metric.get('field', '')
            is_composite = isinstance(field, dict) and 'nume' in field and 'deno' in field

            print(f"\n{'='*60}")
            print(f"分析指标: {metric_name} ({metric_type})")
            print(f"{'='*60}")

            if is_composite:
                # 复合指标：使用 Ratio-of-Sums DID
                nume, deno = field['nume'], field['deno']
                outcome_var_display = f"{nume}/{deno}"

                # 2.1 绘制趋势图（比率指标专用）
                print("\n1. 绘制时间趋势图...")
                self.plot_ratio_trends(metric_name, nume, deno, save_fig=True)

                # 2.2 Ratio-DID 估计
                print("\n2. 进行 Ratio-DID 估计...")
                did_result = self.estimate_ratio_did(metric_name)

                if did_result is None:
                    print(f"警告: {metric_name}的Ratio-DID估计失败，跳过后续分析")
                    continue

                # 2.3 事件研究分析
                print("\n3. 进行事件研究分析...")
                es_result = self.event_study_ratio(metric_name, save_fig=True)

                # 合并结果
                result_dict = {
                    '评估指标': metric_name,
                    'ATT点估计': did_result['att_coef'],
                    '标准误': did_result['att_se'],
                    '95%置信区间': f"[{did_result['att_ci_lower']:.4f}, {did_result['att_ci_upper']:.4f}]",
                    'P值': did_result['att_p'],
                    '是否显著(α=5%)': '是' if did_result['att_sig'] else '否',
                    '相对变化(%)': did_result['relative_change'],
                    '事前趋势是否平行': '是' if es_result.get('parallel_trend', False) else '否',
                    '平行趋势诊断': es_result.get('parallel_trend_status', '')
                }
                all_results.append(result_dict)
                self.att_results[metric_name] = did_result

            else:
                # 原子指标：使用 TWFE
                outcome_var = field if isinstance(field, str) else metric_name

                # 2.1 绘制趋势图
                print("\n1. 绘制时间趋势图...")
                self.plot_trends(outcome_var, metric_name=metric_name, save_fig=True)

                # 2.2 TWFE估计
                print("\n2. 进行TWFE估计...")
                twfe_result = self.estimate_twfe(outcome_var)

                if twfe_result is None:
                    print(f"警告: {outcome_var}的TWFE估计失败，跳过后续分析")
                    continue

                # 2.3 事件研究分析
                print("\n3. 进行事件研究分析...")
                es_result = self.event_study_analysis(outcome_var, metric_name=metric_name, save_fig=True)

                # 合并结果
                result_dict = {
                    '评估指标': metric_name,
                    'ATT点估计': twfe_result['att_coef'],
                    '标准误': twfe_result['att_se'],
                    '95%置信区间': f"[{twfe_result['att_ci_lower']:.4f}, {twfe_result['att_ci_upper']:.4f}]",
                    'P值': twfe_result['att_p'],
                    '是否显著(α=5%)': '是' if twfe_result['att_sig'] else '否',
                    '相对变化(%)': twfe_result['relative_change'],
                    '事前趋势是否平行': '是' if self._check_parallel_trend(es_result) else '否'
                }
                all_results.append(result_dict)
                self.att_results[outcome_var] = twfe_result

        # 3. 保存结果到CSV
        if all_results:
            results_df = pd.DataFrame(all_results)
            csv_path = os.path.join(self.results_dir, 'ATT_Estimates.csv')
            results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"\nATT估计结果已保存至: {csv_path}")
            print("\n分析结果摘要:")
            print(results_df.to_string())

        print(f"\n{'='*60}")
        print("DID分析完成!")
        print(f"所有结果已保存至: {self.results_dir}/")
        print(f"{'='*60}")

        return all_results


# 示例使用代码
if __name__ == "__main__":
    # 示例1: 使用模拟数据
    print("示例: 使用模拟数据运行DID分析")
    print("=" * 60)

    # 生成模拟数据（仿照参考代码的结构）
    np.random.seed(961215)
    n_units = 200
    n_periods = 28  # 14天处理前 + 14天处理后

    # 创建模拟数据
    data = []
    for unit in range(n_units):
        # 处理组：前80个单元
        is_treated = 1 if unit < 80 else 0

        # 单元固定效应
        unit_fe = np.random.normal(0, 1)

        for period in range(n_periods):
            # 时间固定效应
            time_fe = period * 0.5

            # 处理期：从第14期开始
            post = 1 if period >= 14 else 0

            # 处理效应（仅对处理组在处理后）
            treatment_effect = 0
            if is_treated == 1 and post == 1:
                treatment_effect = np.random.normal(5, 1)  # ATT = 5

            # 结果变量
            outcome = 10 + unit_fe + time_fe + treatment_effect + np.random.normal(0, 0.5)

            # 协变量
            cov_numeric = np.random.normal(0, 1)
            cov_categorical = np.random.choice(['A', 'B', 'C'])

            data.append({
                'unit_id': unit,
                'period': period,
                'treated': is_treated,
                'outcome': outcome,
                'cov_numeric': cov_numeric,
                'cov_categorical': cov_categorical
            })

    df = pd.DataFrame(data)
    df.to_csv('simulated_data.csv', index=False)
    print("模拟数据已生成并保存为 'simulated_data.csv'")

    # 初始化DID分析器
    did_analyzer = DiDiDiffinDiff(
        data_path='simulated_data.csv',
        unit_id='unit_id',
        treat_var='treated',
        time_var='period',
        treatment_start=14,  # 处理从第14期开始
        numeric_covariates=['cov_numeric'],
        categorical_covariates=['cov_categorical'],
        outcome_vars=['outcome']
    )

    # 运行完整分析
    results = did_analyzer.run_full_analysis()

    print("\n分析完成! 您可以使用以下代码分析自己的数据:")
    print("""
# 初始化DID分析器
analyzer = DiDiDiffinDiff(
    data_path='your_data.csv',
    unit_id='unit_id_column',
    treat_var='treatment_column',
    time_var='time_column',
    treatment_start=treatment_start_value,
    numeric_covariates=['num_cov1', 'num_cov2'],
    categorical_covariates=['cat_cov1', 'cat_cov2'],
    outcome_vars=['outcome1', 'outcome2']
)

# 运行完整分析
results = analyzer.run_full_analysis()
    """)
