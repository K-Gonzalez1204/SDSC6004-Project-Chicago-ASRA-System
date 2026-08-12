# -*- coding: utf-8 -*-
"""
03_modeling_pipeline.py - 模型训练与评估脚本 (增强版)
Smart City Traffic Safety: Multi-Model Benchmarking Pipeline

功能：
1. 特征工程（时间、空间、环境特征）
2. 多模型竞技 (7个模型: LR, RF, XGBoost, LightGBM, CatBoost, GradientBoosting, AdaBoost)
3. 5折交叉验证评估
4. 最优模型训练与SHAP可解释性分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, f1_score)
from sklearn.model_selection import learning_curve
from sklearn.cluster import MiniBatchKMeans
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import shap

# ============================================================
# 配置参数
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"

INPUT_FILE = DATA_DIR / "Chicago_Final_Dataset.csv"

RANDOM_STATE = 42
N_CLUSTERS = 100
CV_FOLDS = 5


def load_data(filepath: Path) -> pd.DataFrame:
    """加载数据"""
    print(f"加载数据: {filepath}")
    df = pd.read_csv(filepath)
    print(f"  数据规模: {len(df):,} 行")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """特征工程"""
    print("\n执行特征工程...")
    
    # 1. 时间特征
    df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')
    df['Hour'] = df['Start_Time'].dt.hour
    df['Month'] = df['Start_Time'].dt.month
    df['Weekday'] = df['Start_Time'].dt.weekday
    df['Is_Weekend'] = (df['Weekday'] >= 5).astype(int)
    df['Is_Peak_Hour'] = df['Hour'].apply(lambda x: 1 if x in [7,8,9,17,18,19] else 0)
    print("  时间特征: Hour, Month, Weekday, Is_Weekend, Is_Peak_Hour")
    
    # 2. 空间特征 (K-Means Region ID)
    coords = df[['Start_Lat', 'Start_Lng']].values
    kmeans = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, batch_size=1000)
    df['Region_ID'] = kmeans.fit_predict(coords)
    print(f"  空间特征: Region_ID (K={N_CLUSTERS})")
    
    # 3. 天气特征降维 (优化版：多云归入Clear，雷暴归入Rain)
    weather_mapping = {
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
    df['Weather_Simple'] = df['Weather_Condition'].map(weather_mapping).fillna('Other')
    print("  天气特征: Weather_Simple (Clear/Rain/Snow/Fog/Other)")
    
    return df


def prepare_features(df: pd.DataFrame):
    """准备模型特征"""
    print("\n准备模型特征...")
    
    feature_cols = [
        'Hour', 'Month', 'Weekday', 'Is_Weekend', 'Is_Peak_Hour', 'Region_ID',
        'Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Wind_Speed(mph)',
        'Crossing', 'Junction', 'Traffic_Signal'
    ]
    
    # 天气编码
    le_weather = LabelEncoder()
    df['Weather_Encoded'] = le_weather.fit_transform(df['Weather_Simple'])
    feature_cols.append('Weather_Encoded')
    
    # 筛选可用特征
    available_cols = [col for col in feature_cols if col in df.columns]
    X = df[available_cols].copy()
    y = df['Risk_Label'].values
    
    # 填充剩余缺失值
    X = X.fillna(0)
    
    print(f"  特征数量: {len(available_cols)}")
    print(f"  样本数量: {len(X):,}")
    
    return X, y, available_cols


def model_benchmarking(X, y, feature_names):
    """多模型竞技 - 7个模型"""
    print("\n" + "=" * 50)
    print("模型竞技场 - 7个模型 × 5折交叉验证")
    print("=" * 50)

    # 计算类别权重
    pos_weight = (y == 0).sum() / (y == 1).sum()

    # 7个模型定义
    models = {
        '1. Logistic Regression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE),

        '2. KNN': KNeighborsClassifier(
            n_neighbors=5, n_jobs=-1),

        '3. Random Forest': RandomForestClassifier(
            n_estimators=100, class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1),

        '4. Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100, random_state=RANDOM_STATE),

        '5. AdaBoost': AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3),
            n_estimators=100, random_state=RANDOM_STATE),

        '6. XGBoost': xgb.XGBClassifier(
            n_estimators=100, scale_pos_weight=pos_weight, random_state=RANDOM_STATE,
            use_label_encoder=False, eval_metric='logloss', verbosity=0),

        '7. LightGBM': lgb.LGBMClassifier(
            n_estimators=100, class_weight='balanced', random_state=RANDOM_STATE,
            verbose=-1, force_col_wise=True),
    }

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    print("\n正在进行模型评估...")
    for name, model in models.items():
        print(f"  评估 {name}...", end=" ")
        scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
        results[name] = scores
        print(f"ROC-AUC: {scores.mean():.4f} (+/- {scores.std()*2:.4f})")
    
    # 绘制对比箱线图 (优化布局)
    fig, ax = plt.subplots(figsize=(14, 7))
    model_names = list(models.keys())
    box_data = [results[name] for name in model_names]

    # 绘制箱线图
    bp = ax.boxplot(box_data, patch_artist=True)

    # 设置颜色
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # 添加均值线
    means = [results[name].mean() for name in model_names]
    ax.scatter(range(1, len(model_names)+1), means, color='red', marker='D', s=50, zorder=5, label='Mean')

    # 设置标签
    ax.set_xticklabels([name.split('. ')[1] for name in model_names], rotation=30, ha='right')
    ax.set_ylabel('ROC-AUC Score', fontsize=12)
    ax.set_title('Model Comparison: 7 Models × 5-Fold Cross-Validation', fontsize=14)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n箱线图已保存: {FIGURES_DIR / 'model_comparison.png'}")
    
    # 选择最优模型
    best_model_name = max(results, key=lambda k: results[k].mean())
    print(f"\n最优模型: {best_model_name}")

    return models[best_model_name], best_model_name, results


def final_training_and_evaluation(model, X, y, feature_names, model_name: str):
    """最终训练与评估"""
    print("\n" + "=" * 50)
    print(f"最终训练: {model_name}")
    print("=" * 50)

    # 划分训练/测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # 训练模型
    model.fit(X_train, y_train)

    # 预测
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # 评估指标
    print("\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=['Low Risk', 'High Risk']))

    auc_score = roc_auc_score(y_test, y_prob)
    print(f"Test ROC-AUC: {auc_score:.4f}")

    # C1: 混淆矩阵热力图
    print("  生成 C1: 混淆矩阵热力图...")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Low Risk', 'High Risk'],
                yticklabels=['Low Risk', 'High Risk'],
                annot_kws={'size': 16})
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(f'C1: Confusion Matrix - {model_name}\n(Test Set: {len(y_test):,} samples)', fontsize=14)
    # 添加统计信息
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    info_text = f'Accuracy: {accuracy:.3f} | Precision: {precision:.3f} | Recall: {recall:.3f}'
    plt.figtext(0.5, 0.01, info_text, ha='center', fontsize=10, style='italic')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'C1_model_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 绘制 ROC 曲线 (已有，重命名)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'{model_name} (AUC = {auc_score:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.fill_between(fpr, tpr, alpha=0.2)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (Receiver Operating Characteristic)')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'C0_model_roc_curve.png', dpi=150)
    plt.close()
    print(f"  ROC曲线已保存: {FIGURES_DIR / 'C0_model_roc_curve.png'}")

    # C2: Precision-Recall 曲线
    print("  生成 C2: Precision-Recall 曲线...")
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
    ap_score = average_precision_score(y_test, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(recall_vals, precision_vals, 'g-', linewidth=2,
             label=f'{model_name} (AP = {ap_score:.3f})')
    plt.fill_between(recall_vals, precision_vals, alpha=0.2, color='green')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('C2: Precision-Recall Curve\n(More informative for imbalanced data)')
    plt.legend(loc='lower left')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'C2_model_pr_curve.png', dpi=150)
    plt.close()

    # C3: 特征重要性柱状图
    print("  生成 C3: 特征重要性柱状图...")
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(feature_names)))
        bars = ax.barh(range(len(feature_names)), importances[indices], color=colors)
        ax.set_yticks(range(len(feature_names)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.invert_yaxis()
        ax.set_xlabel('Feature Importance')
        ax.set_title(f'C3: Feature Importance - {model_name}\n(Built-in feature_importances_)')
        # 添加数值标注
        for bar, imp in zip(bars, importances[indices]):
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                    f'{imp:.3f}', va='center', fontsize=9)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'C3_model_feature_importance.png', dpi=150, bbox_inches='tight')
        plt.close()

    # 保存模型
    model_path = MODELS_DIR / f'best_model_{model_name.lower().replace(" ", "_")}.pkl'
    joblib.dump(model, model_path)
    print(f"  模型已保存: {model_path}")

    return model, X_train, X_test, y_train, y_test, y_prob


def generate_learning_curve(model, X, y, model_name: str):
    """C4: 生成学习曲线"""
    print("  生成 C4: 学习曲线...")

    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=5, scoring='roc_auc',
        train_sizes=np.linspace(0.1, 1.0, 10),
        random_state=RANDOM_STATE, n_jobs=-1
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_sizes, train_mean, 'o-', color='#3498db', label='Training Score')
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color='#3498db')
    ax.plot(train_sizes, val_mean, 'o-', color='#e74c3c', label='Validation Score')
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2, color='#e74c3c')

    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('ROC-AUC Score')
    ax.set_title(f'C4: Learning Curve - {model_name}\n(Detecting Overfitting/Underfitting)')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    ax.set_ylim([0.6, 1.0])

    # 添加诊断信息
    gap = train_mean[-1] - val_mean[-1]
    if gap > 0.05:
        diagnosis = "⚠️ High variance (overfitting risk)"
    elif val_mean[-1] < 0.75:
        diagnosis = "⚠️ High bias (underfitting risk)"
    else:
        diagnosis = "✅ Good fit"
    plt.figtext(0.5, 0.01, f'Final Gap: {gap:.3f} | {diagnosis}', ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'C4_model_learning_curve.png', dpi=150, bbox_inches='tight')
    plt.close()


def shap_analysis(model, X_test, feature_names, model_name: str):
    """SHAP 可解释性分析 (包含 C5)"""
    print("\n" + "=" * 50)
    print("SHAP 可解释性分析")
    print("=" * 50)

    # 采样以加速计算
    sample_size = min(500, len(X_test))
    X_sample = X_test.sample(n=sample_size, random_state=RANDOM_STATE)

    # 创建 SHAP 解释器
    if 'XGBoost' in model_name:
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.TreeExplainer(model) if hasattr(model, 'estimators_') else None

    if explainer:
        shap_values = explainer.shap_values(X_sample)

        # 处理二分类情况
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        # 原有 Summary Plot (重命名)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.title('SHAP Summary Plot - Feature Impact on Prediction')
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'C0_shap_summary.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  SHAP Summary Plot 已保存: {FIGURES_DIR / 'C0_shap_summary.png'}")

        # C5: SHAP 依赖图 (Hour 特征)
        print("  生成 C5: SHAP 依赖图 (Hour)...")
        hour_idx = list(feature_names).index('Hour') if 'Hour' in feature_names else 0

        fig, ax = plt.subplots(figsize=(10, 6))
        shap.dependence_plot(hour_idx, shap_values, X_sample,
                            feature_names=feature_names, ax=ax, show=False)
        ax.set_title('C5: SHAP Dependence Plot - Hour\n(How Hour affects prediction)')
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'C5_shap_dependence_hour.png', dpi=150, bbox_inches='tight')
        plt.close()

    else:
        print("当前模型不支持 SHAP TreeExplainer")


def main():
    """主执行函数"""
    print("=" * 60)
    print("Smart City Traffic Safety - Modeling Pipeline")
    print("=" * 60)

    # 确保输出目录存在
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: 加载数据
    df = load_data(INPUT_FILE)

    # Step 2: 特征工程
    df = feature_engineering(df)

    # Step 3: 准备特征
    X, y, feature_names = prepare_features(df)

    # Step 4: 模型竞技
    best_model, best_model_name, results = model_benchmarking(X, y, feature_names)

    # Step 5: 最终训练与评估 (包含 C1, C2, C3)
    trained_model, X_train, X_test, y_train, y_test, y_prob = final_training_and_evaluation(
        best_model, X, y, feature_names, best_model_name)

    # Step 6: 生成学习曲线 (C4)
    # 使用新实例避免已训练模型的问题
    fresh_model = xgb.XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        scale_pos_weight=len(y[y==0])/len(y[y==1]),
        random_state=RANDOM_STATE, use_label_encoder=False, eval_metric='logloss'
    )
    generate_learning_curve(fresh_model, X, y, best_model_name)

    # Step 7: SHAP 分析 (包含 C5)
    shap_analysis(trained_model, X_test, feature_names, best_model_name)

    print("\n" + "=" * 60)
    print("Modeling Pipeline 完成!")
    print(f"共生成图表: C0-C5 (6张)")
    print("=" * 60)


if __name__ == "__main__":
    main()

