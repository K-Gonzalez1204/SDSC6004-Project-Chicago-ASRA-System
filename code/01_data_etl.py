# -*- coding: utf-8 -*-
"""
01_data_etl.py - 数据提取与清洗脚本 (增强版)
Smart City Traffic Safety: Chicago Accident Data ETL Pipeline

功能：
1. 分块读取大规模源数据 (US_Accidents_March23.csv)
2. 提取芝加哥地区事故数据
3. 异常值过滤：删除负数时长和超过24小时的记录
4. 按季度填充气象数据缺失值（保留季节性特征）
5. 构建二分类标签 (High Risk / Low Risk)
6. 导出清洗后数据集
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# ============================================================
# 配置参数
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "output" / "figures"
SOURCE_FILE = DATA_DIR / "US_Accidents_March23.csv"
OUTPUT_FILE = DATA_DIR / "Chicago_Final_Dataset.csv"

CHUNK_SIZE = 100000  # 分块读取大小
TARGET_CITY = "Chicago"
MAX_DURATION_MINUTES = 1440  # 最大允许时长：24小时

# 需要保留的列
COLUMNS_TO_KEEP = [
    'ID', 'Severity', 'Start_Time', 'End_Time',
    'Start_Lat', 'Start_Lng', 'City', 'State', 'Zipcode',
    'Temperature(F)', 'Humidity(%)', 'Pressure(in)', 'Visibility(mi)',
    'Wind_Speed(mph)', 'Weather_Condition',
    'Amenity', 'Crossing', 'Junction', 'Railway', 'Station', 'Stop', 'Traffic_Signal',
    'Sunrise_Sunset'
]

# 气象数值型列（按季度填充）
WEATHER_NUMERIC_COLS = ['Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Wind_Speed(mph)', 'Pressure(in)']

# 分类型列（用众数填充）
CATEGORICAL_COLS = ['Weather_Condition', 'Sunrise_Sunset']


def load_chicago_data_chunked(filepath: Path, chunksize: int = CHUNK_SIZE) -> pd.DataFrame:
    """分块读取数据并过滤芝加哥记录"""
    print(f"开始分块读取数据: {filepath}")
    print(f"Chunk Size: {chunksize:,}")
    
    chicago_chunks = []
    total_rows = 0
    chicago_rows = 0
    
    for i, chunk in enumerate(pd.read_csv(filepath, chunksize=chunksize, low_memory=False)):
        total_rows += len(chunk)
        chicago_chunk = chunk[chunk['City'] == TARGET_CITY]
        chicago_rows += len(chicago_chunk)
        
        if len(chicago_chunk) > 0:
            chicago_chunks.append(chicago_chunk)
        
        if (i + 1) % 10 == 0:
            print(f"  已处理 {total_rows:,} 行, 芝加哥记录: {chicago_rows:,}")
    
    print(f"读取完成! 总行数: {total_rows:,}, 芝加哥记录: {chicago_rows:,}")
    print(f"数据保留率: {chicago_rows/total_rows*100:.2f}%")
    
    return pd.concat(chicago_chunks, ignore_index=True)


def filter_duration_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """过滤时长异常值"""
    print("\n异常值过滤 (Duration Sanity Check)...")
    initial_count = len(df)

    # 计算事故持续时间
    df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')
    df['End_Time'] = pd.to_datetime(df['End_Time'], errors='coerce')
    df['Duration_Min'] = (df['End_Time'] - df['Start_Time']).dt.total_seconds() / 60

    # 1. 删除负数时长 (结束时间早于开始时间)
    negative_count = (df['Duration_Min'] < 0).sum()
    df = df[df['Duration_Min'] >= 0]
    print(f"  删除负数时长: {negative_count:,} 条")

    # 2. 删除过长时长 (超过24小时)
    long_count = (df['Duration_Min'] > MAX_DURATION_MINUTES).sum()
    df = df[df['Duration_Min'] <= MAX_DURATION_MINUTES]
    print(f"  删除过长时长 (>24h): {long_count:,} 条")

    print(f"  异常值过滤后: {len(df):,} 行 (移除 {initial_count - len(df):,} 条)")
    return df


def fill_by_quarter(df: pd.DataFrame) -> pd.DataFrame:
    """按季度填充气象数据缺失值（保留季节性特征）"""
    print("\n按季度填充气象数据...")

    # 提取季度
    df['Quarter'] = df['Start_Time'].dt.quarter

    # 统计各季度填充情况
    fill_stats = {}

    for col in WEATHER_NUMERIC_COLS:
        if col not in df.columns:
            continue

        missing_before = df[col].isna().sum()
        if missing_before == 0:
            continue

        # 按季度计算均值并填充
        for q in [1, 2, 3, 4]:
            quarter_mask = df['Quarter'] == q
            quarter_mean = df.loc[quarter_mask, col].mean()

            # 如果该季度全为空，使用全局均值
            if pd.isna(quarter_mean):
                quarter_mean = df[col].mean()

            # 填充该季度的缺失值
            fill_mask = quarter_mask & df[col].isna()
            df.loc[fill_mask, col] = quarter_mean

        missing_after = df[col].isna().sum()
        filled = missing_before - missing_after
        if filled > 0:
            fill_stats[col] = filled

    # 移除临时列
    df = df.drop(columns=['Quarter'])

    if fill_stats:
        print(f"  按季度填充完成: {fill_stats}")
    else:
        print(f"  无需填充（数据完整）")

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """数据清洗"""
    print("\n开始数据清洗...")
    initial_count = len(df)

    # 1. 选择需要的列
    available_cols = [col for col in COLUMNS_TO_KEEP if col in df.columns]
    df = df[available_cols].copy()
    print(f"  保留 {len(available_cols)} 个特征列")

    # 2. 去重
    df = df.drop_duplicates()
    print(f"  去重后: {len(df):,} 行 (移除 {initial_count - len(df):,} 条重复)")

    # 3. 删除坐标缺失的记录
    df = df.dropna(subset=['Start_Lat', 'Start_Lng'])
    print(f"  删除坐标缺失后: {len(df):,} 行")

    # 4. 异常值过滤（时长检查）
    df = filter_duration_anomalies(df)

    # 5. 按季度填充气象数据（保留季节性）
    df = fill_by_quarter(df)

    # 6. 填充剩余数值型缺失值（全局中位数兜底）
    for col in WEATHER_NUMERIC_COLS:
        if col in df.columns and df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # 7. 填充分类型缺失值（众数）
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown'
            df[col] = df[col].fillna(mode_val)
    print(f"  分类型缺失值已用众数填充")

    return df


def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    """构建二分类标签"""
    print("\n构建风险标签...")
    
    # High Risk (1): Severity >= 3
    # Low Risk (0): Severity <= 2
    df['Risk_Label'] = (df['Severity'] >= 3).astype(int)
    
    high_risk_count = df['Risk_Label'].sum()
    low_risk_count = len(df) - high_risk_count
    
    print(f"  High Risk (Severity >= 3): {high_risk_count:,} ({high_risk_count/len(df)*100:.1f}%)")
    print(f"  Low Risk (Severity <= 2): {low_risk_count:,} ({low_risk_count/len(df)*100:.1f}%)")
    
    return df


def generate_etl_figures(df: pd.DataFrame, data_flow_stats: dict):
    """生成数据工程相关图表 (A1-A4)"""
    print("\n生成数据工程图表...")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # A1: 数据清洗流程图 (Data Flow Sankey-style Bar)
    print("  生成 A1: 数据清洗流程图...")
    fig, ax = plt.subplots(figsize=(10, 6))
    stages = list(data_flow_stats.keys())
    counts = list(data_flow_stats.values())
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']
    bars = ax.barh(stages, counts, color=colors[:len(stages)])
    ax.set_xlabel('Number of Records')
    ax.set_title('A1: Data Cleaning Pipeline - Record Count at Each Stage')
    ax.invert_yaxis()
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + 1000, bar.get_y() + bar.get_height()/2,
                f'{count:,}', va='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'A1_etl_data_flow.png', dpi=150, bbox_inches='tight')
    plt.close()

    # A2: 缺失值热力图
    print("  生成 A2: 缺失值热力图...")
    fig, ax = plt.subplots(figsize=(12, 6))
    missing_cols = ['Temperature(F)', 'Humidity(%)', 'Visibility(mi)',
                    'Wind_Speed(mph)', 'Pressure(in)', 'Weather_Condition']
    available_cols = [c for c in missing_cols if c in df.columns]
    missing_pct = df[available_cols].isnull().sum() / len(df) * 100
    colors = ['#27ae60' if x < 1 else '#f39c12' if x < 5 else '#e74c3c' for x in missing_pct]
    bars = ax.bar(range(len(available_cols)), missing_pct, color=colors)
    ax.set_xticks(range(len(available_cols)))
    ax.set_xticklabels([c.replace('(', '\n(') for c in available_cols], rotation=0)
    ax.set_ylabel('Missing Percentage (%)')
    ax.set_title('A2: Missing Value Analysis by Column (After Cleaning)')
    ax.axhline(y=1, color='orange', linestyle='--', alpha=0.7, label='1% threshold')
    ax.legend()
    for bar, pct in zip(bars, missing_pct):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{pct:.2f}%', ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'A2_etl_missing_values.png', dpi=150, bbox_inches='tight')
    plt.close()

    # A3: 按季度温度分布箱线图
    print("  生成 A3: 按季度温度分布...")
    if 'Start_Time' in df.columns and 'Temperature(F)' in df.columns:
        df_temp = df.copy()
        df_temp['Start_Time'] = pd.to_datetime(df_temp['Start_Time'], errors='coerce')
        df_temp['Quarter'] = df_temp['Start_Time'].dt.quarter
        df_temp['Quarter_Label'] = df_temp['Quarter'].map({1:'Q1 (Winter)', 2:'Q2 (Spring)',
                                                            3:'Q3 (Summer)', 4:'Q4 (Fall)'})
        fig, ax = plt.subplots(figsize=(10, 6))
        quarter_order = ['Q1 (Winter)', 'Q2 (Spring)', 'Q3 (Summer)', 'Q4 (Fall)']
        palette = {'Q1 (Winter)': '#3498db', 'Q2 (Spring)': '#2ecc71',
                   'Q3 (Summer)': '#e74c3c', 'Q4 (Fall)': '#f39c12'}
        sns.boxplot(data=df_temp, x='Quarter_Label', y='Temperature(F)',
                    order=quarter_order, palette=palette, ax=ax)
        ax.set_xlabel('Quarter')
        ax.set_ylabel('Temperature (°F)')
        ax.set_title('A3: Temperature Distribution by Quarter\n(Justification for Quarterly Imputation)')
        # 添加均值标注
        for i, q in enumerate(quarter_order):
            q_data = df_temp[df_temp['Quarter_Label'] == q]['Temperature(F)']
            mean_val = q_data.mean()
            ax.text(i, mean_val + 2, f'μ={mean_val:.1f}°F', ha='center', fontsize=9, fontweight='bold')
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'A3_etl_temperature_by_quarter.png', dpi=150, bbox_inches='tight')
        plt.close()

    # A4: 标签分布饼图
    print("  生成 A4: 标签分布饼图...")
    if 'Risk_Label' in df.columns:
        fig, ax = plt.subplots(figsize=(8, 8))
        label_counts = df['Risk_Label'].value_counts().sort_index()
        labels = ['Low Risk\n(Severity ≤ 2)', 'High Risk\n(Severity ≥ 3)']
        colors = ['#2ecc71', '#e74c3c']
        explode = (0.02, 0.02)
        wedges, texts, autotexts = ax.pie(label_counts, labels=labels, colors=colors,
                                           autopct='%1.1f%%', explode=explode,
                                           textprops={'fontsize': 12}, startangle=90)
        autotexts[0].set_fontsize(14)
        autotexts[1].set_fontsize(14)
        ax.set_title('A4: Risk Label Distribution\n(Binary Classification Target)', fontsize=14)
        # 添加数量标注
        total = label_counts.sum()
        ax.text(0, -1.3, f'Total: {total:,} records | Low: {label_counts[0]:,} | High: {label_counts[1]:,}',
                ha='center', fontsize=10)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'A4_etl_label_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()

    print(f"  ETL 图表已保存到: {FIGURES_DIR}")


def main():
    """主执行函数"""
    print("=" * 60)
    print("Smart City Traffic Safety - ETL Pipeline")
    print("=" * 60)

    # 确保输出目录存在
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 记录数据流量统计
    data_flow_stats = {}

    # Step 1: 分块读取并过滤芝加哥数据
    df = load_chicago_data_chunked(SOURCE_FILE)
    data_flow_stats['1. Source (US Total)'] = 7728394  # 源数据总量
    data_flow_stats['2. Chicago Filter'] = len(df)

    # Step 2: 数据清洗
    df = clean_data(df)
    data_flow_stats['3. After Cleaning'] = len(df)

    # Step 3: 构建标签
    df = create_labels(df)
    data_flow_stats['4. Final Dataset'] = len(df)

    # Step 4: 生成图表
    generate_etl_figures(df, data_flow_stats)

    # Step 5: 保存结果
    print(f"\n保存清洗后数据到: {OUTPUT_FILE}")
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"最终数据集: {len(df):,} 行, {len(df.columns)} 列")

    print("\n" + "=" * 60)
    print("ETL Pipeline 完成!")
    print("=" * 60)

    return df


if __name__ == "__main__":
    df = main()

