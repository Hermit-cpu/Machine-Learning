import pandas as pd
import numpy as np
import os
import warnings

warnings.filterwarnings('ignore')
from collections import Counter

import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
sns.set(font='SimHei')                        # 设置 seaborn 的字体为黑体

# 机器学习相关库
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             f1_score, accuracy_score, precision_score, recall_score,
                             roc_curve, auc)
from sklearn.feature_selection import SelectFromModel

# 不平衡数据处理库
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours
from imblearn.combine import SMOTEENN


def load_and_preprocess_data(normal_dir, disorder_dir):
    """
    加载所有正常组和障碍组的特征数据并合并
    """
    all_data = []
    labels = []
    subject_ids = []

    print("=" * 60)
    print("加载数据...")

    # 加载正常组数据 (标签为0)
    print("\n加载正常组数据...")
    normal_files = [f for f in os.listdir(normal_dir) if f.endswith('.xlsx')]
    for file in normal_files:
        try:
            file_path = os.path.join(normal_dir, file)
            df = pd.read_excel(file_path)
            df['Subject_ID'] = file.replace('.xlsx', '')
            all_data.append(df)
            labels.extend([0] * len(df))  # 正常组标签为0
            subject_ids.extend([file.replace('.xlsx', '')] * len(df))
            print(f"  ✓ 正常组: {file}, 样本数: {len(df)}")
        except Exception as e:
            print(f"  ✗ 加载文件 {file} 时出错: {e}")

    # 加载障碍组数据 (标签为1)
    print("\n加载障碍组数据...")
    disorder_files = [f for f in os.listdir(disorder_dir) if f.endswith('.xlsx')]
    for file in disorder_files:
        try:
            file_path = os.path.join(disorder_dir, file)
            df = pd.read_excel(file_path)
            df['Subject_ID'] = file.replace('.xlsx', '')
            all_data.append(df)
            labels.extend([1] * len(df))  # 障碍组标签为1
            subject_ids.extend([file.replace('.xlsx', '')] * len(df))
            print(f"  ✓ 障碍组: {file}, 样本数: {len(df)}")
        except Exception as e:
            print(f"  ✗ 加载文件 {file} 时出错: {e}")

    if not all_data:
        raise ValueError("未找到任何数据文件")

    # 合并所有数据
    combined_data = pd.concat(all_data, ignore_index=True)
    combined_data['Label'] = labels
    combined_data['Subject_ID'] = subject_ids

    print("\n" + "=" * 60)
    print("数据汇总:")
    print(f"总样本数: {len(combined_data)}")
    normal_count = sum(combined_data['Label'] == 0)
    disorder_count = sum(combined_data['Label'] == 1)
    print(f"正常组样本数: {normal_count} ({normal_count / len(combined_data) * 100:.1f}%)")
    print(f"障碍组样本数: {disorder_count} ({disorder_count / len(combined_data) * 100:.1f}%)")
    print(f"不平衡比例: {normal_count / disorder_count:.2f}:1")

    return combined_data


def preprocess_data(data, exclude_cols=None):
    """
    数据预处理：准备特征和标签
    """
    if exclude_cols is None:
        exclude_cols = ['Label', 'Subject_ID', 'Segment', 'Start_Time', 'End_Time',
                        'Sleep_Stage', 'Deep_Stage_Code', 'Sleep Stage', 'Deep Stage Code',
                        'Start', 'End', 'Start Time(s)', 'End Time(s)']

    print("\n" + "=" * 60)
    print("数据预处理...")

    # 确定要排除的列（只排除存在的列）
    cols_to_exclude = [col for col in exclude_cols if col in data.columns]
    print(f"排除的列: {cols_to_exclude}")

    # 特征列
    X = data.drop(columns=cols_to_exclude)

    # 标签列
    y = data['Label'].values

    # 保存特征名称
    feature_names = X.columns.tolist()

    # 检查数据类型，确保所有特征都是数值类型
    print("\n检查数据类型...")
    non_numeric_cols = []
    for col in X.columns:
        if X[col].dtype == 'object':
            try:
                X[col] = pd.to_numeric(X[col], errors='coerce')
                if X[col].isnull().any():
                    non_numeric_cols.append(col)
            except:
                non_numeric_cols.append(col)

    if non_numeric_cols:
        print(f"  删除非数值列: {non_numeric_cols}")
        X = X.drop(columns=non_numeric_cols)
        feature_names = X.columns.tolist()

    # 检查缺失值
    missing_values = X.isnull().sum().sum()
    if missing_values > 0:
        print(f"  发现 {missing_values} 个缺失值，使用中位数填充...")
        for col in X.columns:
            if X[col].isnull().any():
                median_val = X[col].median()
                X[col] = X[col].fillna(median_val)
    else:
        print("  没有发现缺失值")
    print(f"\n预处理完成:")
    print(f"  特征矩阵形状: {X.shape}")
    print(f"  标签分布: {Counter(y)}")
    print(f"  特征数量: {len(feature_names)}")

    return X, y, feature_names


def exploratory_data_analysis(X, y, feature_names):
    """
    探索性数据分析
    """
    print("\n" + "=" * 60)
    print("探索性数据分析...")

    # 创建DataFrame用于分析
    df_analysis = pd.DataFrame(X, columns=feature_names)
    df_analysis['Label'] = y

    # 1. 特征统计摘要
    print("\n1. 特征统计摘要 (前10个特征):")
    stats_summary = df_analysis.describe()
    print(stats_summary.loc[['mean', 'std', 'min', 'max']].T.head(10))

    # 2. 相关性分析
    print("\n2. 特征相关性分析:")
    correlation_matrix = df_analysis.corr()
    correlation_with_label = correlation_matrix['Label'].drop('Label')

    # 找出与标签相关性最高的特征
    top_corr_features = correlation_with_label.abs().sort_values(ascending=False).head(10)
    print("与标签相关性最高的10个特征:")
    for feature, corr in top_corr_features.items():
        print(f"  {feature}: {corr:.4f}")

    # 可视化相关性
    plt.figure(figsize=(12, 8))
    top_features = top_corr_features.index.tolist() + ['Label']
    top_corr_matrix = df_analysis[top_features].corr()
    sns.heatmap(top_corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Top 10 特征与标签的相关性热图')
    plt.tight_layout()
    plt.show()

    return top_corr_features


def standardize_data(X_train, X_test):
    """
    步骤1: 数据标准化
    """
    print("\n" + "=" * 60)
    print("步骤1: 数据标准化")
    print("=" * 60)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"训练集标准化完成: {X_train_scaled.shape}")
    print(f"测试集标准化完成: {X_test_scaled.shape}")
    print(f"特征均值 (前5个): {scaler.mean_[:5]}")
    print(f"特征标准差 (前5个): {scaler.scale_[:5]}")
    
    return X_train_scaled, X_test_scaled, scaler


def handle_imbalance(X_train, y_train, method='smoteenn'):
    """
    处理数据不平衡
    
    参数:
        method: 'none', 'smote', 'smoteenn'
    """
    print("\n" + "=" * 60)
    print(f"处理数据不平衡 (方法: {method})")
    print("=" * 60)
    
    print(f"原始训练集分布: {Counter(y_train)}")
    print(f"不平衡比例: {sum(y_train == 0) / sum(y_train == 1):.2f}:1")
    
    if method == 'none':
        print("不进行重采样处理")
        return X_train, y_train
    
    elif method == 'smote':
        print("使用SMOTE过采样...")
        smote = SMOTE(sampling_strategy='auto', random_state=42, k_neighbors=3)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    
    elif method == 'smoteenn':
        print("使用SMOTE-ENN组合采样...")
        smote = SMOTE(sampling_strategy='auto', random_state=42, k_neighbors=3)
        enn = EditedNearestNeighbours(sampling_strategy='all', n_neighbors=3)
        smote_enn = SMOTEENN(smote=smote, enn=enn, random_state=42)
        X_resampled, y_resampled = smote_enn.fit_resample(X_train, y_train)
    
    else:
        raise ValueError(f"未知的方法: {method}")
    
    print(f"重采样后训练集分布: {Counter(y_resampled)}")
    print(f"重采样后样本数: {len(y_resampled)}")
    print(f"新增样本数: {len(y_resampled) - len(y_train)}")
    
    return X_resampled, y_resampled


def select_features(X_train, y_train, X_test, feature_names, threshold='median'):
    """
    特征选择
    """
    print("\n" + "=" * 60)
    print(f"特征选择 (阈值: {threshold})")
    print("=" * 60)
    
    print(f"原始特征数: {X_train.shape[1]}")
    
    # 使用随机森林进行特征重要性评估
    print("训练随机森林评估特征重要性...")
    rf_selector = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf_selector.fit(X_train, y_train)
    
    # 获取特征重要性
    importances = rf_selector.feature_importances_
    importance_df = pd.DataFrame({
        '特征': feature_names,
        '重要性': importances
    }).sort_values('重要性', ascending=False)
    
    print("\n特征重要性排序 (Top 10):")
    for idx, row in importance_df.head(10).iterrows():
        print(f"  {row['特征']}: {row['重要性']:.6f}")
    
    # 选择特征
    selector = SelectFromModel(rf_selector, threshold=threshold, prefit=True)
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)
    
    # 获取选中的特征
    selected_mask = selector.get_support()
    selected_features = [feature_names[i] for i, selected in enumerate(selected_mask) if selected]
    
    print(f"\n选择的特征数: {len(selected_features)}")
    print(f"特征选择后训练集形状: {X_train_selected.shape}")
    print(f"特征选择后测试集形状: {X_test_selected.shape}")
    
    if len(selected_features) <= 15:
        print(f"\n选择的特征列表:")
        for i, feat in enumerate(selected_features, 1):
            print(f"  {i}. {feat}")
    
    return X_train_selected, X_test_selected, selected_features, importance_df


def train_random_forest(X_train, y_train, use_class_weight=True):
    """
    训练随机森林模型
    """
    print("\n" + "=" * 60)
    print("训练随机森林模型")
    print("=" * 60)
    
    print(f"训练集形状: {X_train.shape}")
    print(f"训练集标签分布: {Counter(y_train)}")
    
    # 创建随机森林分类器
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        bootstrap=True,
        random_state=42,
        class_weight='balanced' if use_class_weight else None,
        n_jobs=-1,
        verbose=0
    )
    
    print("\n模型参数:")
    print(f"  n_estimators: {rf_model.n_estimators}")
    print(f"  max_depth: {rf_model.max_depth}")
    print(f"  min_samples_split: {rf_model.min_samples_split}")
    print(f"  min_samples_leaf: {rf_model.min_samples_leaf}")
    print(f"  class_weight: {rf_model.class_weight}")
    
    print("\n开始训练...")
    rf_model.fit(X_train, y_train)
    print("训练完成！")
    
    return rf_model


def evaluate_model(model, X_test, y_test, model_name="模型"):
    """
    模型评估
    """
    print("\n" + "=" * 60)
    print(f"步骤5: {model_name}评估")
    print("=" * 60)
    
    # 预测
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # 计算评估指标
    results = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    # 打印评估结果
    print(f"\n{model_name}性能:")
    print(f"  准确率: {results['accuracy']:.4f}")
    print(f"  精确率: {results['precision']:.4f}")
    print(f"  召回率: {results['recall']:.4f}")
    print(f"  F1分数: {results['f1']:.4f}")
    print(f"  ROC AUC: {results['roc_auc']:.4f}")
    
    print(f"\n混淆矩阵:")
    print(results['confusion_matrix'])
    
    print(f"\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=['正常', '障碍']))
    
    return results


def train_and_evaluate_model_modular(X_train, y_train, X_test, y_test, feature_names):
    """
    模块化训练和评估模型
    """
    print("\n" + "=" * 70)
    print("开始模块化训练流程")
    print("=" * 70)
    
    # 步骤1: 数据标准化
    X_train_scaled, X_test_scaled, scaler = standardize_data(X_train, X_test)
    
    # 步骤2: 处理数据不平衡
    X_train_resampled, y_train_resampled = handle_imbalance(
        X_train_scaled, y_train, method='smoteenn'
    )
    
    # 步骤3: 特征选择
    X_train_selected, X_test_selected, selected_features, importance_df = select_features(
        X_train_resampled, y_train_resampled, X_test_scaled, 
        feature_names, threshold='median'
    )
    
    # 步骤4: 训练模型
    rf_model = train_random_forest(X_train_selected, y_train_resampled, use_class_weight=True)
    
    # 步骤5: 评估模型
    results = evaluate_model(rf_model, X_test_selected, y_test, model_name="随机森林")
    
    # 添加特征重要性到结果
    # 获取选中特征的重要性
    selected_importances = rf_model.feature_importances_
    selected_importance_df = pd.DataFrame({
        '特征': selected_features,
        '重要性': selected_importances
    }).sort_values('重要性', ascending=False)
    
    results['feature_importances'] = selected_importance_df
    results['selected_features'] = selected_features
    results['all_feature_importances'] = importance_df
    
    return rf_model, results, scaler


def compare_imbalance_methods(X_train, y_train, X_test, y_test, feature_names):
    """
    比较不同不平衡处理方法的效果
    """
    print("\n" + "=" * 60)
    print("比较不同不平衡处理方法...")
    print("=" * 60)

    methods = ['none', 'smote', 'smoteenn']
    results_comparison = []

    for method in methods:
        print(f"\n--- 方法: {method} ---")

        # 步骤1: 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 步骤2: 处理不平衡
        X_train_resampled, y_train_resampled = handle_imbalance(
            X_train_scaled, y_train, method=method
        )
        
        # 步骤3: 训练模型（不使用特征选择，保持公平比较）
        use_class_weight = (method == 'none')  # 只有不处理不平衡时使用类别权重
        rf_model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced' if use_class_weight else None
        )
        rf_model.fit(X_train_resampled, y_train_resampled)
        
        # 步骤4: 评估
        y_pred = rf_model.predict(X_test_scaled)
        y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

        # 计算评估指标
        metrics = {
            '方法': method,
            '准确率': accuracy_score(y_test, y_pred),
            'F1分数': f1_score(y_test, y_pred),
            'ROC AUC': roc_auc_score(y_test, y_pred_proba),
            '召回率': recall_score(y_test, y_pred),
            '精确率': precision_score(y_test, y_pred)
        }

        results_comparison.append(metrics)
        print(f"  准确率: {metrics['准确率']:.4f}, F1: {metrics['F1分数']:.4f}, "
              f"ROC AUC: {metrics['ROC AUC']:.4f}")

    # 创建比较DataFrame
    comparison_df = pd.DataFrame(results_comparison)

    # 可视化比较结果
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    metrics_to_plot = ['准确率', 'F1分数', 'ROC AUC', '召回率']
    for i, metric in enumerate(metrics_to_plot):
        axes[i].bar(range(len(methods)), comparison_df[metric])
        axes[i].set_xticks(range(len(methods)))
        axes[i].set_xticklabels(methods)
        axes[i].set_title(f'{metric}比较')
        axes[i].set_ylim([0, 1])

        # 在柱子上添加数值
        for j, value in enumerate(comparison_df[metric]):
            axes[i].text(j, value + 0.02, f'{value:.3f}', ha='center')

    plt.tight_layout()
    plt.show()

    return comparison_df


def visualize_feature_importance(importance_df, model_results):
    """
    可视化特征重要性
    """
    print("\n" + "=" * 60)
    print("可视化特征重要性...")

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Top 10特征重要性条形图
    top_n = min(15, len(importance_df))
    top_features = importance_df.head(top_n)

    axes[0, 0].barh(range(top_n), top_features['重要性'])
    axes[0, 0].set_yticks(range(top_n))
    axes[0, 0].set_yticklabels(top_features['特征'], fontsize=9)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel('特征重要性')
    axes[0, 0].set_title(f'Top {top_n} 特征重要性')

    # 2. 混淆矩阵热图
    cm = model_results['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
                xticklabels=['正常 (预测)', '障碍 (预测)'],
                yticklabels=['正常 (实际)', '障碍 (实际)'])
    axes[0, 1].set_title('混淆矩阵')
    axes[0, 1].set_ylabel('实际标签')
    axes[0, 1].set_xlabel('预测标签')

    # 3. 模型性能指标条形图
    metrics = ['准确率', '精确率', '召回率', 'F1分数', 'ROC AUC']
    values = [
        model_results['accuracy'],
        model_results['precision'],
        model_results['recall'],
        model_results['f1'],
        model_results['roc_auc']
    ]

    x_pos = np.arange(len(metrics))
    axes[1, 0].bar(x_pos, values, color=['blue', 'green', 'red', 'purple', 'orange'])
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(metrics, rotation=45)
    axes[1, 0].set_ylabel('分数')
    axes[1, 0].set_title('模型性能指标')
    axes[1, 0].set_ylim([0, 1])

    # 在柱子上添加数值
    for i, v in enumerate(values):
        axes[1, 0].text(i, v + 0.02, f'{v:.3f}', ha='center')

    # 4. 特征重要性饼图 (Top 5)
    top_5_features = importance_df.head(5)
    axes[1, 1].pie(top_5_features['重要性'],
                   labels=top_5_features['特征'],
                   autopct='%1.1f%%',
                   startangle=90)
    axes[1, 1].set_title('Top 5特征重要性分布')

    plt.tight_layout()
    plt.show()


def main_modular():
    """
    主函数
    """
    print("=" * 70)
    print("睡眠障碍二分类分析 - 模块化随机森林")
    print("=" * 70)

    try:
        # 设置路径
        NORMAL_DATA_DIR = "D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠正常组\\最终数据"
        DISORDER_DATA_DIR = "D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠障碍组\\最终数据"

        # 1. 加载数据
        data = load_and_preprocess_data(NORMAL_DATA_DIR, DISORDER_DATA_DIR)

        # 2. 数据预处理
        X, y, feature_names = preprocess_data(data)

        # 3. 探索性数据分析
        top_corr_features = exploratory_data_analysis(X, y, feature_names)

        # 4. 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )

        print(f"\n数据划分:")
        print(f"  训练集: {X_train.shape}, 分布: {Counter(y_train)}")
        print(f"  测试集: {X_test.shape}, 分布: {Counter(y_test)}")

        # 5. 比较不同不平衡处理方法
        comparison_df = compare_imbalance_methods(
            X_train, y_train, X_test, y_test, feature_names
        )

        print("\n" + "=" * 60)
        print("不同方法比较结果:")
        print(comparison_df.to_string(index=False))
        
        # 打印最佳方法
        best_method = comparison_df.loc[comparison_df['F1分数'].idxmax(), '方法']
        print(f"\n最佳方法 (基于F1分数): {best_method}")

        # 6. 使用模块化流程训练最终模型
        print("\n" + "=" * 70)
        print("训练最终模型 (完整模块化流程)")
        print("=" * 70)

        rf_model, results, scaler = train_and_evaluate_model_modular(
            X_train, y_train, X_test, y_test, feature_names
        )

        # 7. 可视化结果
        visualize_feature_importance(results['feature_importances'], results)
        
        # 8. 绘制ROC曲线
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(results['y_test'], results['y_pred_proba'])
        roc_auc_score_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC曲线 (AUC = {roc_auc_score_val:.3f}')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假正率')
        plt.ylabel('真正率')
        plt.title('ROC曲线')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.show()

        print("\n" + "=" * 70)
        print("重要发现:")
        print("=" * 70)
        print(f"1. 最佳不平衡处理方法: {best_method}")
        print(f"2. 最终模型F1分数: {results['f1']:.4f}")
        print(f"3. 最终模型ROC AUC: {results['roc_auc']:.4f}")
        print(f"4. 选择的特征数: {len(results['selected_features'])}")
        print(f"5. 最重要的5个特征:")
        for idx, row in results['feature_importances'].head(5).iterrows():
            print(f"   - {row['特征']}: {row['重要性']:.6f}")

        print("\n" + "=" * 70)
        print("分析完成！")
        print("=" * 70)

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main_modular()