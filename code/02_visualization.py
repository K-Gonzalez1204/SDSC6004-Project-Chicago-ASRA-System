# -*- coding: utf-8 -*-
"""
02_visualization.py - 交互式可视化脚本 (性能优化版)
Smart City Traffic Safety: Chicago Multi-Dimensional Risk Map Generator

性能优化：
1. 坐标精度降到4位小数 (精度约11米，减少约40%数据量)
2. 使用共享数据源 + JavaScript 动态过滤 (数据只存储一份)
3. 懒加载：非默认图层在用户点击时才渲染
4. 使用 Canvas 渲染器提升性能
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import MiniBatchKMeans
from pathlib import Path
import json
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
OUTPUT_DIR = PROJECT_ROOT / "output" / "maps"
FIGURES_DIR = PROJECT_ROOT / "output" / "figures"

INPUT_FILE = DATA_DIR / "Chicago_Final_Dataset.csv"
OUTPUT_FILE = OUTPUT_DIR / "Chicago_Risk_System.html"

N_CLUSTERS = 100
CHICAGO_CENTER = [41.8781, -87.6298]
COORD_PRECISION = 4  # 坐标精度 (4位小数 ≈ 11米)

# 天气类别映射 (优化版：多云归入Clear，雷暴归入Rain)
WEATHER_MAPPING = {
    # Clear: 晴朗/多云 (非恶劣天气)
    'Clear': 'Clear', 'Fair': 'Clear', 'Partly Cloudy': 'Clear',
    'Cloudy': 'Clear', 'Overcast': 'Clear', 'Scattered Clouds': 'Clear',
    'Mostly Cloudy': 'Clear', 'Mostly Cloudy / Windy': 'Clear',
    'Cloudy / Windy': 'Clear', 'Fair / Windy': 'Clear', 'Partly Cloudy / Windy': 'Clear',
    # Rain: 雨/雷暴
    'Rain': 'Rain', 'Light Rain': 'Rain', 'Heavy Rain': 'Rain', 'Drizzle': 'Rain',
    'Light Drizzle': 'Rain', 'Light Rain / Windy': 'Rain', 'Rain / Windy': 'Rain',
    'Heavy Rain / Windy': 'Rain', 'Light Drizzle / Windy': 'Rain',
    'T-Storm': 'Rain', 'Thunderstorm': 'Rain', 'Thunder': 'Rain',
    'Light Rain with Thunder': 'Rain', 'Light Thunderstorms and Rain': 'Rain',
    'Thunderstorms and Rain': 'Rain', 'Heavy T-Storm': 'Rain',
    'Heavy Thunderstorms and Rain': 'Rain', 'Thunder in the Vicinity': 'Rain',
    'T-Storm / Windy': 'Rain',
    # Snow: 雪/冻雨/冰粒
    'Snow': 'Snow', 'Light Snow': 'Snow', 'Heavy Snow': 'Snow', 'Wintry Mix': 'Snow',
    'Light Snow / Windy': 'Snow', 'Snow / Windy': 'Snow', 'Blowing Snow / Windy': 'Snow',
    'Light Snow and Sleet': 'Snow', 'Light Snow and Sleet / Windy': 'Snow',
    'Wintry Mix / Windy': 'Snow', 'Light Freezing Drizzle': 'Snow',
    'Light Freezing Rain': 'Snow', 'Light Ice Pellets': 'Snow',
    # Fog: 雾/霾
    'Fog': 'Fog', 'Haze': 'Fog', 'Mist': 'Fog', 'Smoke': 'Fog', 'Drizzle and Fog': 'Fog'
}


def load_data(filepath: Path) -> pd.DataFrame:
    """加载清洗后的数据"""
    print(f"加载数据: {filepath}")
    df = pd.read_csv(filepath)
    print(f"  数据规模: {len(df):,} 行")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """特征工程：添加时间和天气分类"""
    print("\n特征工程...")

    df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')
    df['Hour'] = df['Start_Time'].dt.hour
    df['Weekday'] = df['Start_Time'].dt.weekday
    df['Is_Weekend'] = (df['Weekday'] >= 5).astype(int)
    df['Is_Peak_Hour'] = df['Hour'].apply(lambda x: 1 if x in [7,8,9,17,18,19] else 0)
    df['Weather_Simple'] = df['Weather_Condition'].map(WEATHER_MAPPING).fillna('Other')

    # 降低坐标精度以减少数据量
    df['Start_Lat'] = df['Start_Lat'].round(COORD_PRECISION)
    df['Start_Lng'] = df['Start_Lng'].round(COORD_PRECISION)

    print(f"  时间特征: Hour, Weekday, Is_Weekend, Is_Peak_Hour")
    print(f"  天气分类: {df['Weather_Simple'].value_counts().to_dict()}")
    print(f"  坐标精度: {COORD_PRECISION} 位小数")
    return df


def perform_spatial_clustering(df: pd.DataFrame, n_clusters: int = N_CLUSTERS):
    """对事故位置进行 MiniBatchKMeans 空间聚类"""
    print(f"\n执行空间聚类 (K={n_clusters})...")

    coords = df[['Start_Lat', 'Start_Lng']].values
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=1000)
    df['Cluster_ID'] = kmeans.fit_predict(coords)

    cluster_stats = df.groupby('Cluster_ID').agg({
        'Start_Lat': 'mean', 'Start_Lng': 'mean',
        'Risk_Label': ['sum', 'count']
    }).reset_index()
    cluster_stats.columns = ['Cluster_ID', 'Center_Lat', 'Center_Lng', 'High_Risk_Count', 'Total_Count']
    cluster_stats['High_Risk_Ratio'] = cluster_stats['High_Risk_Count'] / cluster_stats['Total_Count']

    print(f"  聚类完成，生成 {n_clusters} 个风险区域")
    return df, cluster_stats


def prepare_data_json(df: pd.DataFrame, cluster_stats: pd.DataFrame) -> str:
    """准备紧凑的 JSON 数据（单一数据源）"""
    print("\n准备优化后的数据结构...")

    # 将 Weather_Simple 映射为数字以减少体积
    weather_map = {'Clear': 0, 'Rain': 1, 'Snow': 2, 'Fog': 3, 'Other': 4}

    # 构建紧凑数据结构: [lat, lng, risk, peak, weekend, weather]
    compact_data = []
    for _, row in df.iterrows():
        compact_data.append([
            row['Start_Lat'],
            row['Start_Lng'],
            int(row['Risk_Label']),
            int(row['Is_Peak_Hour']),
            int(row['Is_Weekend']),
            weather_map.get(row['Weather_Simple'], 4)
        ])

    # 聚类中心数据
    centers = []
    for _, row in cluster_stats.iterrows():
        centers.append([
            round(row['Center_Lat'], COORD_PRECISION),
            round(row['Center_Lng'], COORD_PRECISION),
            int(row['Cluster_ID']),
            int(row['Total_Count']),
            int(row['High_Risk_Count']),
            round(row['High_Risk_Ratio'], 3)
        ])

    data_obj = {'points': compact_data, 'centers': centers}
    json_str = json.dumps(data_obj, separators=(',', ':'))

    size_mb = len(json_str) / 1024 / 1024
    print(f"  数据大小: {size_mb:.2f} MB (共 {len(compact_data):,} 条记录)")
    return json_str


def generate_html(data_json: str) -> str:
    """生成优化后的 HTML（懒加载 + 动态过滤）"""

    html_template = '''<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Chicago Traffic Risk System</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>
    <style>
        body { margin: 0; padding: 0; }
        #map { position: absolute; top: 0; bottom: 0; width: 100%; }
        .layer-control {
            position: absolute; top: 10px; right: 10px; z-index: 1000;
            background: white; padding: 10px; border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.2); max-height: 90vh; overflow-y: auto;
        }
        .layer-control h3 { margin: 0 0 10px 0; font-size: 14px; }
        .layer-group { margin-bottom: 8px; }
        .layer-group-title { font-weight: bold; font-size: 12px; margin-bottom: 4px; color: #666; }
        .layer-btn {
            display: block; width: 100%; padding: 6px 10px; margin: 2px 0;
            border: 1px solid #ddd; border-radius: 4px; cursor: pointer;
            background: #f8f8f8; font-size: 12px; text-align: left;
        }
        .layer-btn:hover { background: #e8e8e8; }
        .layer-btn.active { background: #4CAF50; color: white; border-color: #4CAF50; }
        .loading { position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
            background: rgba(255,255,255,0.9); padding: 20px; border-radius: 8px; z-index: 2000; }
        .stats { position: absolute; bottom: 10px; left: 10px; z-index: 1000;
            background: rgba(255,255,255,0.9); padding: 8px 12px; border-radius: 4px; font-size: 12px; }
    </style>
</head>
<body>
    <div id="map"></div>
    <div id="loading" class="loading">加载中...</div>
    <div class="layer-control">
        <h3>🗺️ 图层控制</h3>
        <div class="layer-group">
            <div class="layer-group-title">基础</div>
            <button class="layer-btn active" data-layer="all">📊 全部事故</button>
        </div>
        <div class="layer-group">
            <div class="layer-group-title">严重度</div>
            <button class="layer-btn" data-layer="high">🔴 高危事故</button>
            <button class="layer-btn" data-layer="low">🟢 低危事故</button>
        </div>
        <div class="layer-group">
            <div class="layer-group-title">时段</div>
            <button class="layer-btn" data-layer="peak">🚗 高峰时段</button>
            <button class="layer-btn" data-layer="offpeak">🌙 非高峰</button>
        </div>
        <div class="layer-group">
            <div class="layer-group-title">周期</div>
            <button class="layer-btn" data-layer="weekday">📅 工作日</button>
            <button class="layer-btn" data-layer="weekend">🎉 周末</button>
        </div>
        <div class="layer-group">
            <div class="layer-group-title">天气</div>
            <button class="layer-btn" data-layer="clear">☀️ Clear</button>
            <button class="layer-btn" data-layer="rain">🌧️ Rain</button>
            <button class="layer-btn" data-layer="snow">❄️ Snow</button>
            <button class="layer-btn" data-layer="fog">🌫️ Fog</button>
            <button class="layer-btn" data-layer="other">🌤️ Other</button>
        </div>
        <div class="layer-group">
            <div class="layer-group-title">空间聚类</div>
            <button class="layer-btn" data-layer="centers">📍 风险中心</button>
        </div>
    </div>
    <div class="stats" id="stats">总记录: 加载中...</div>

<script>
// 数据 (单一数据源)
const DATA = ''' + data_json + ''';

// 初始化地图
const map = L.map('map').setView([41.8781, -87.6298], 11);
L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png', {
    maxZoom: 19
}).addTo(map);

// 热力图配置
const heatConfigs = {
    all:     { gradient: {0.4: 'blue', 0.65: 'lime', 0.8: 'yellow', 1: 'red'} },
    high:    { gradient: {0.4: 'yellow', 0.7: 'orange', 1: 'darkred'} },
    low:     { gradient: {0.4: 'lightgreen', 0.7: 'green', 1: 'darkgreen'} },
    peak:    { gradient: {0.4: 'purple', 0.7: 'magenta', 1: 'red'} },
    offpeak: { gradient: {0.4: 'lightblue', 0.7: 'blue', 1: 'darkblue'} }
};

// 过滤函数
const filters = {
    all:     p => true,
    high:    p => p[2] === 1,
    low:     p => p[2] === 0,
    peak:    p => p[3] === 1,
    offpeak: p => p[3] === 0,
    weekday: p => p[4] === 0,
    weekend: p => p[4] === 1,
    clear:   p => p[5] === 0,
    rain:    p => p[5] === 1,
    snow:    p => p[5] === 2,
    fog:     p => p[5] === 3,
    other:   p => p[5] === 4
};

let currentLayer = null;
let centersLayer = null;

// 创建热力图层
function createHeatLayer(layerName) {
    const filterFn = filters[layerName];
    const points = DATA.points.filter(filterFn).map(p => [p[0], p[1], 1]);
    const config = heatConfigs[layerName] || heatConfigs.all;
    return L.heatLayer(points, { radius: 12, blur: 15, maxZoom: 13, ...config });
}

// 创建聚类中心图层
function createCentersLayer() {
    const layer = L.layerGroup();
    DATA.centers.forEach(c => {
        const ratio = c[5];
        const color = ratio > 0.6 ? 'darkred' : ratio > 0.4 ? 'orange' : 'green';
        L.circleMarker([c[0], c[1]], {
            radius: 6 + ratio * 12, color: color, fillColor: color,
            fillOpacity: 0.6, weight: 1
        }).bindPopup(`<b>区域 #${c[2]}</b><br>总事故: ${c[3]}<br>高危: ${c[4]} (${(ratio*100).toFixed(1)}%)`).addTo(layer);
    });
    return layer;
}

// 切换图层
function switchLayer(layerName) {
    // 移除当前热力图
    if (currentLayer) map.removeLayer(currentLayer);

    // 更新按钮状态
    document.querySelectorAll('.layer-btn').forEach(btn => {
        if (btn.dataset.layer === layerName) {
            btn.classList.add('active');
        } else if (btn.dataset.layer !== 'centers') {
            btn.classList.remove('active');
        }
    });

    // 聚类中心单独处理（可叠加）
    if (layerName === 'centers') {
        const btn = document.querySelector('[data-layer="centers"]');
        if (centersLayer) {
            map.removeLayer(centersLayer);
            centersLayer = null;
            btn.classList.remove('active');
        } else {
            centersLayer = createCentersLayer();
            centersLayer.addTo(map);
            btn.classList.add('active');
        }
        return;
    }

    // 创建新热力图
    currentLayer = createHeatLayer(layerName);
    currentLayer.addTo(map);

    // 更新统计
    const count = DATA.points.filter(filters[layerName]).length;
    document.getElementById('stats').textContent = `当前图层: ${count.toLocaleString()} 条记录`;
}

// 绑定事件
document.querySelectorAll('.layer-btn').forEach(btn => {
    btn.addEventListener('click', () => switchLayer(btn.dataset.layer));
});

// 初始化
document.getElementById('loading').style.display = 'none';
document.getElementById('stats').textContent = `总记录: ${DATA.points.length.toLocaleString()} 条`;
switchLayer('all');
</script>
</body>
</html>'''

    return html_template


def main():
    """主执行函数"""
    print("=" * 60)
    print("Smart City Traffic Safety - Optimized Visualization")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: 加载数据
    df = load_data(INPUT_FILE)

    # Step 2: 特征工程
    df = engineer_features(df)

    # Step 3: 空间聚类
    df, cluster_stats = perform_spatial_clustering(df)

    # Step 4: 准备数据
    data_json = prepare_data_json(df, cluster_stats)

    # Step 5: 生成 HTML
    print("\n生成优化后的 HTML...")
    html_content = generate_html(data_json)

    # Step 6: 保存地图
    print(f"保存地图到: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write(html_content)

    # Step 7: 生成 EDA 图表
    generate_eda_figures(df)

    print("\n" + "=" * 60)
    print("Visualization Pipeline 完成!")
    print("优化效果:")
    print("  - 数据只存储一份 (共享数据源)")
    print("  - 坐标精度 4 位小数 (减少约 40% 体积)")
    print("  - 懒加载: 切换图层时才计算过滤")
    print("  - 支持 12 个图层自由切换")
    print("  - 生成 7 张 EDA 图表")
    print("=" * 60)


def generate_eda_figures(df: pd.DataFrame):
    """生成 EDA 图表 (B1-B7)"""
    print("\n生成 EDA 图表...")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # B1: 事故小时分布
    print("  生成 B1: 事故小时分布...")
    fig, ax = plt.subplots(figsize=(12, 6))
    hourly_counts = df['Hour'].value_counts().sort_index()
    colors = ['#e74c3c' if h in [7,8,9,17,18,19] else '#3498db' for h in range(24)]
    bars = ax.bar(range(24), [hourly_counts.get(h, 0) for h in range(24)], color=colors)
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Number of Accidents')
    ax.set_title('B1: Hourly Distribution of Traffic Accidents\n(Red = Peak Hours: 7-9 AM, 5-7 PM)')
    ax.set_xticks(range(24))
    ax.axhline(y=hourly_counts.mean(), color='orange', linestyle='--', label=f'Mean: {hourly_counts.mean():.0f}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'B1_eda_hourly_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    # B2: 事故月份分布
    print("  生成 B2: 事故月份分布...")
    df['Month'] = df['Start_Time'].dt.month
    fig, ax = plt.subplots(figsize=(12, 6))
    monthly_counts = df['Month'].value_counts().sort_index()
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, 12))
    bars = ax.bar(range(1, 13), [monthly_counts.get(m, 0) for m in range(1, 13)], color=colors)
    ax.set_xlabel('Month')
    ax.set_ylabel('Number of Accidents')
    ax.set_title('B2: Monthly Distribution of Traffic Accidents\n(Seasonal Trends)')
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names)
    ax.axhline(y=monthly_counts.mean(), color='black', linestyle='--', label=f'Mean: {monthly_counts.mean():.0f}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'B2_eda_monthly_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    # B3: 星期分布
    print("  生成 B3: 星期分布...")
    fig, ax = plt.subplots(figsize=(10, 6))
    weekday_counts = df['Weekday'].value_counts().sort_index()
    weekday_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    colors = ['#3498db']*5 + ['#e74c3c']*2  # 工作日蓝色，周末红色
    bars = ax.bar(range(7), [weekday_counts.get(w, 0) for w in range(7)], color=colors)
    ax.set_xlabel('Day of Week')
    ax.set_ylabel('Number of Accidents')
    ax.set_title('B3: Weekday Distribution of Traffic Accidents\n(Blue = Weekdays, Red = Weekend)')
    ax.set_xticks(range(7))
    ax.set_xticklabels(weekday_names)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'B3_eda_weekday_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    # B4: 天气分布饼图
    print("  生成 B4: 天气分布饼图...")
    fig, ax = plt.subplots(figsize=(10, 8))
    weather_counts = df['Weather_Simple'].value_counts()
    colors = {'Clear': '#f1c40f', 'Rain': '#3498db', 'Snow': '#ecf0f1',
              'Fog': '#95a5a6', 'Other': '#bdc3c7'}
    pie_colors = [colors.get(w, '#bdc3c7') for w in weather_counts.index]
    wedges, texts, autotexts = ax.pie(weather_counts, labels=weather_counts.index,
                                       colors=pie_colors, autopct='%1.1f%%',
                                       textprops={'fontsize': 11}, startangle=90,
                                       explode=[0.02]*len(weather_counts))
    ax.set_title('B4: Weather Condition Distribution\n(Optimized Classification)', fontsize=14)
    # 添加图例
    legend_labels = [f'{w}: {weather_counts[w]:,}' for w in weather_counts.index]
    ax.legend(wedges, legend_labels, title="Weather", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'B4_eda_weather_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    # B5: 天气 vs 严重度堆叠柱状图
    print("  生成 B5: 天气 vs 严重度分析...")
    fig, ax = plt.subplots(figsize=(10, 6))
    weather_severity = df.groupby(['Weather_Simple', 'Risk_Label']).size().unstack(fill_value=0)
    weather_order = ['Clear', 'Rain', 'Snow', 'Fog', 'Other']
    weather_severity = weather_severity.reindex([w for w in weather_order if w in weather_severity.index])
    weather_severity.plot(kind='bar', stacked=True, ax=ax, color=['#2ecc71', '#e74c3c'], width=0.7)
    ax.set_xlabel('Weather Condition')
    ax.set_ylabel('Number of Accidents')
    ax.set_title('B5: Weather vs Severity Distribution\n(Stacked: Green=Low Risk, Red=High Risk)')
    ax.legend(['Low Risk', 'High Risk'], title='Severity')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    # 添加高危比例标注
    for i, weather in enumerate(weather_severity.index):
        total = weather_severity.loc[weather].sum()
        high_pct = weather_severity.loc[weather, 1] / total * 100 if total > 0 else 0
        ax.text(i, total + 100, f'{high_pct:.1f}%', ha='center', fontsize=9, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'B5_eda_weather_vs_severity.png', dpi=150, bbox_inches='tight')
    plt.close()

    # B6: 高峰时段 vs 严重度
    print("  生成 B6: 高峰时段 vs 严重度分析...")
    fig, ax = plt.subplots(figsize=(8, 6))
    peak_severity = df.groupby(['Is_Peak_Hour', 'Risk_Label']).size().unstack(fill_value=0)
    peak_severity.index = ['Off-Peak', 'Peak Hour']
    peak_severity.plot(kind='bar', stacked=True, ax=ax, color=['#2ecc71', '#e74c3c'], width=0.6)
    ax.set_xlabel('Time Period')
    ax.set_ylabel('Number of Accidents')
    ax.set_title('B6: Peak Hour vs Severity Distribution\n(Peak: 7-9 AM, 5-7 PM)')
    ax.legend(['Low Risk', 'High Risk'], title='Severity')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    # 添加高危比例标注
    for i, period in enumerate(peak_severity.index):
        total = peak_severity.loc[period].sum()
        high_pct = peak_severity.loc[period, 1] / total * 100 if total > 0 else 0
        ax.text(i, total + 200, f'High Risk: {high_pct:.1f}%', ha='center', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'B6_eda_peak_vs_severity.png', dpi=150, bbox_inches='tight')
    plt.close()

    # B7: 多维度相关性热力图
    print("  生成 B7: 特征相关性热力图...")
    fig, ax = plt.subplots(figsize=(10, 8))
    numeric_cols = ['Hour', 'Weekday', 'Is_Weekend', 'Is_Peak_Hour',
                    'Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Risk_Label']
    available_cols = [c for c in numeric_cols if c in df.columns]
    corr_matrix = df[available_cols].corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                fmt='.2f', square=True, linewidths=0.5, ax=ax,
                cbar_kws={'shrink': 0.8})
    ax.set_title('B7: Feature Correlation Heatmap\n(Focus on Risk_Label correlations)', fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'B7_eda_correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  EDA 图表已保存到: {FIGURES_DIR}")


if __name__ == "__main__":
    main()

