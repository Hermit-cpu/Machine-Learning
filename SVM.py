import pandas as pd
import numpy as np
import os
import warnings

warnings.filterwarnings('ignore')
from collections import Counter

# 数据预处理和特征工程
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, accuracy_score, precision_score, recall_score, roc_curve, auc

# 处理不平衡数据
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours

# 可视化
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
sns.set(font='SimHei')                        # 设置 seaborn 的字体为黑体


def load_and_prepare_data(normal_dir, disorder_dir):
    """
    加载正常组和障碍组的特征数据并合并
    """
    all_data = []
    labels = []
    subject_ids = []

    # 加载正常组数据 (标签为0)
    print("加载正常组数据...")
    normal_files = [f for f in os.listdir(normal_dir) if f.endswith('.xlsx')]
    for file in normal_files:
        try:
            df = pd.read_excel(os.path.join(normal_dir, file))
            df['Subject_ID'] = file.replace('.xlsx', '')
            all_data.append(df)
            labels.extend([0] * len(df))  # 正常组标签为0
            subject_ids.extend([file.replace('.xlsx', '')] * len(df))
            print(f"  已加载: {file}, 样本数: {len(df)}")
        except Exception as e:
            print(f"  加载文件 {file} 时出错: {e}")

    # 加载障碍组数据 (标签为1)
    print("\n加载障碍组数据...")
    disorder_files = [f for f in os.listdir(disorder_dir) if f.endswith('.xlsx')]
    for file in disorder_files:
        try:
            df = pd.read_excel(os.path.join(disorder_dir, file))
            df['Subject_ID'] = file.replace('.xlsx', '')
            all_data.append(df)
            labels.extend([1] * len(df))  # 障碍组标签为1
            subject_ids.extend([file.replace('.xlsx', '')] * len(df))
            print(f"  已加载: {file}, 样本数: {len(df)}")
        except Exception as e:
            print(f"  加载文件 {file} 时出错: {e}")

    if not all_data:
        raise ValueError("未找到任何数据文件")

    # 合并所有数据
    combined_data = pd.concat(all_data, ignore_index=True)
    combined_data['Label'] = labels
    combined_data['Subject_ID'] = subject_ids

    print(f"\n数据汇总:")
    print(f"  总样本数: {len(combined_data)}")
    print(f"  正常组样本数: {sum(labels == 0 for labels in combined_data['Label'])}")
    print(f"  障碍组样本数: {sum(labels == 1 for labels in combined_data['Label'])}")
    print(f"  特征数量: {combined_data.shape[1] - 3}")  # 减去Label、Subject_ID和Segment列

    return combined_data


def prepare_features_and_labels(data, exclude_cols=None):
    """
    准备特征和标签，排除不必要的列
    """
    if exclude_cols is None:
        exclude_cols = ['Label', 'Subject_ID', 'Segment', 'Start_Time', 'End_Time', 'Sleep_Stage']
    
    # 确定要排除的列
    cols_to_exclude = [col for col in exclude_cols if col in data.columns]
    
    # 识别所有非数值列
    non_numeric_cols = data.select_dtypes(include=['object']).columns.tolist()
    cols_to_exclude = list(set(cols_to_exclude + non_numeric_cols))

    # 特征列
    X = data.drop(columns=cols_to_exclude)

    # 标签列
    y = data['Label'].values

    # 保存特征名称
    feature_names = X.columns.tolist()

    print(f"\n特征准备完成:")
    print(f"  特征矩阵形状: {X.shape}")
    print(f"  标签分布: {Counter(y)}")
    print(f"  使用的特征数: {len(feature_names)}")
    print(f"  排除的列: {cols_to_exclude}")

    return X, y, feature_names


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
    步骤2: 处理数据不平衡
    
    参数:
        method: 'none', 'smote', 'smoteenn'
    """
    print("\n" + "=" * 60)
    print(f"步骤2: 处理数据不平衡 (方法: {method})")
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


def select_features_univariate(X_train, y_train, X_test, feature_names, k=15, score_func='f_classif'):
    """
    步骤3: 单变量特征选择 (使用F检验或互信息)
    """
    print("\n" + "=" * 60)
    print(f"步骤3: 单变量特征选择 (方法: {score_func}, k={k})")
    print("=" * 60)
    
    print(f"原始特征数: {X_train.shape[1]}")
    
    # 选择评分函数
    if score_func == 'f_classif':
        score_function = f_classif
        print("使用F检验评分...")
    elif score_func == 'mutual_info':
        score_function = mutual_info_classif
        print("使用互信息评分...")
    else:
        raise ValueError(f"未知的评分函数: {score_func}")
    
    # 创建特征选择器
    selector = SelectKBest(score_func=score_function, k=k)
    
    # 拟合并转换数据
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    # 获取选中的特征
    selected_mask = selector.get_support()
    selected_features = [feature_names[i] for i, selected in enumerate(selected_mask) if selected]
    
    # 获取特征得分
    scores = selector.scores_
    feature_scores = pd.DataFrame({
        '特征': feature_names,
        '得分': scores
    }).sort_values('得分', ascending=False)
    
    print(f"\n特征评分排序 (Top 10):")
    for idx, row in feature_scores.head(10).iterrows():
        print(f"  {row['特征']}: {row['得分']:.4f}")
    
    print(f"\n选择的特征数: {len(selected_features)}")
    print(f"特征选择后训练集形状: {X_train_selected.shape}")
    print(f"特征选择后测试集形状: {X_test_selected.shape}")
    
    if len(selected_features) <= 20:
        print(f"\n选择的特征列表:")
        for i, feat in enumerate(selected_features, 1):
            print(f"  {i}. {feat}")
    
    return X_train_selected, X_test_selected, selected_features, feature_scores


def train_svm(X_train, y_train, kernel='rbf', C=1.0, gamma='scale'):
    """
    步骤4: 训练SVM模型
    """
    print("\n" + "=" * 60)
    print("步骤4: 训练SVM模型")
    print("=" * 60)
    
    print(f"训练集形状: {X_train.shape}")
    print(f"训练集标签分布: {Counter(y_train)}")
    
    # 创建SVM分类器
    svm_model = SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        probability=True,
        random_state=42,
        class_weight='balanced'
    )
    
    print(f"\n模型参数:")
    print(f"  kernel: {svm_model.kernel}")
    print(f"  C: {svm_model.C}")
    print(f"  gamma: {svm_model.gamma}")
    print(f"  class_weight: {svm_model.class_weight}")
    
    print("\n开始训练...")
    svm_model.fit(X_train, y_train)
    print("训练完成！")
    
    # 显示支持向量信息
    print(f"\n支持向量数: {len(svm_model.support_)}")
    print(f"支持向量占比: {len(svm_model.support_) / len(y_train) * 100:.2f}%")
    
    return svm_model


def evaluate_model(model, X_test, y_test, model_name="SVM"):
    """
    步骤5: 模型评估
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


def train_and_evaluate_model_modular(X_train, y_train, X_test, y_test, feature_names, 
                                     k_features=15, score_func='f_classif'):
    """
    模块化训练和评估SVM模型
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
    
    # 步骤3: 特征选择（使用单变量特征选择）
    X_train_selected, X_test_selected, selected_features, feature_scores = select_features_univariate(
        X_train_resampled, y_train_resampled, X_test_scaled, 
        feature_names, k=k_features, score_func=score_func
    )
    
    # 步骤4: 训练SVM模型
    svm_model = train_svm(X_train_selected, y_train_resampled, kernel='rbf', C=1.0)
    
    # 步骤5: 评估模型
    results = evaluate_model(svm_model, X_test_selected, y_test, model_name="SVM")
    
    # 添加选择的特征信息到结果
    results['selected_features'] = selected_features
    results['feature_scores'] = feature_scores
    
    return svm_model, results, scaler


def visualize_results(results):
    """
    可视化模型结果
    """
    print("\n" + "=" * 60)
    print("可视化结果...")
    print("=" * 60)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 混淆矩阵热图
    cm = results['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['正常', '障碍'],
                yticklabels=['正常', '障碍'])
    axes[0, 0].set_title('混淆矩阵')
    axes[0, 0].set_ylabel('实际标签')
    axes[0, 0].set_xlabel('预测标签')
    
    # 2. 模型性能指标条形图
    metrics = ['准确率', '精确率', '召回率', 'F1分数', 'ROC AUC']
    values = [
        results['accuracy'],
        results['precision'],
        results['recall'],
        results['f1'],
        results['roc_auc']
    ]
    
    x_pos = np.arange(len(metrics))
    axes[0, 1].bar(x_pos, values, color=['blue', 'green', 'red', 'purple', 'orange'])
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels(metrics, rotation=45)
    axes[0, 1].set_ylabel('分数')
    axes[0, 1].set_title('模型性能指标')
    axes[0, 1].set_ylim([0, 1])
    
    # 在柱子上添加数值
    for i, v in enumerate(values):
        axes[0, 1].text(i, v + 0.02, f'{v:.3f}', ha='center')
    
    # 3. ROC曲线
    fpr, tpr, _ = roc_curve(results['y_test'], results['y_pred_proba'])
    roc_auc_val = auc(fpr, tpr)
    
    axes[1, 0].plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC曲线 (AUC = {roc_auc_val:.3f})')
    axes[1, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[1, 0].set_xlim([0.0, 1.0])
    axes[1, 0].set_ylim([0.0, 1.05])
    axes[1, 0].set_xlabel('假正率')
    axes[1, 0].set_ylabel('真正率')
    axes[1, 0].set_title('ROC曲线')
    axes[1, 0].legend(loc="lower right")
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 特征得分 Top 15
    if 'feature_scores' in results:
        top_features = results['feature_scores'].head(15)
        feature_names_plot = [f[:20] + '...' if len(f) > 20 else f for f in top_features['特征']]
        
        axes[1, 1].barh(range(len(top_features)), top_features['得分'])
        axes[1, 1].set_yticks(range(len(top_features)))
        axes[1, 1].set_yticklabels(feature_names_plot[::-1], fontsize=8)
        axes[1, 1].invert_yaxis()
        axes[1, 1].set_xlabel('特征得分')
        axes[1, 1].set_title('Top 15 特征得分')
    
    plt.tight_layout()
    plt.show()


def compare_feature_selection_methods(X_train, y_train, X_test, y_test, feature_names):
    """
    比较不同特征选择方法的效果
    """
    print("\n" + "=" * 60)
    print("比较不同特征选择方法...")
    print("=" * 60)
    
    methods = ['f_classif', 'mutual_info']
    k_values = [10, 15, 20]
    results_comparison = []
    
    for method in methods:
        for k in k_values:
            print(f"\n--- 方法: {method}, k={k} ---")
            
            # 标准化
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # 处理不平衡
            X_train_resampled, y_train_resampled = handle_imbalance(
                X_train_scaled, y_train, method='smoteenn'
            )
            
            # 特征选择
            X_train_selected, X_test_selected, selected_features, _ = select_features_univariate(
                X_train_resampled, y_train_resampled, X_test_scaled,
                feature_names, k=k, score_func=method
            )
            
            # 训练SVM
            svm_model = train_svm(X_train_selected, y_train_resampled, kernel='rbf', C=1.0)
            
            # 评估
            y_pred = svm_model.predict(X_test_selected)
            y_pred_proba = svm_model.predict_proba(X_test_selected)[:, 1]
            
            metrics = {
                '方法': method,
                'k': k,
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
    
    print("\n" + "=" * 60)
    print("不同方法比较结果:")
    print(comparison_df.to_string(index=False))
    
    # 找出最佳配置
    best_idx = comparison_df['F1分数'].idxmax()
    best_config = comparison_df.loc[best_idx]
    print(f"\n最佳配置 (基于F1分数):")
    print(f"  方法: {best_config['方法']}")
    print(f"  k: {best_config['k']}")
    print(f"  F1分数: {best_config['F1分数']:.4f}")
    
    return comparison_df, best_config


def main():
    """
    主函数 - 模块化实现
    """
    print("=" * 70)
    print("EEG睡眠障碍分类分析 - 模块化SVM")
    print("=" * 70)

    # 设置路径
    NORMAL_DATA_DIR = "D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠正常组\\最终数据"
    DISORDER_DATA_DIR = "D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠障碍组\\最终数据"

    try:
        # 1. 加载和准备数据
        print("\n1. 加载数据...")
        data = load_and_prepare_data(NORMAL_DATA_DIR, DISORDER_DATA_DIR)

        # 2. 准备特征和标签
        print("\n2. 准备特征和标签...")
        X, y, feature_names = prepare_features_and_labels(data)

        # 3. 划分训练集和测试集
        print("\n3. 划分训练集和测试集...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )

        print(f"\n数据划分:")
        print(f"  训练集: {X_train.shape}, 分布: {Counter(y_train)}")
        print(f"  测试集: {X_test.shape}, 分布: {Counter(y_test)}")

        # 4. 比较不同特征选择方法
        print("\n4. 比较不同特征选择方法...")
        comparison_df, best_config = compare_feature_selection_methods(
            X_train, y_train, X_test, y_test, feature_names
        )

        # 5. 使用最佳配置训练最终模型
        print("\n" + "=" * 70)
        print("5. 使用最佳配置训练最终模型")
        print("=" * 70)

        svm_model, results, scaler = train_and_evaluate_model_modular(
            X_train, y_train, X_test, y_test, feature_names,
            k_features=int(best_config['k']),
            score_func=best_config['方法']
        )

        # 6. 可视化结果
        print("\n6. 可视化结果...")
        visualize_results(results)

        print("\n" + "=" * 70)
        print("重要发现:")
        print("=" * 70)
        print(f"1. 最佳特征选择方法: {best_config['方法']}")
        print(f"2. 最佳特征数: {int(best_config['k'])}")
        print(f"3. 最终模型F1分数: {results['f1']:.4f}")
        print(f"4. 最终模型ROC AUC: {results['roc_auc']:.4f}")
        print(f"5. 选择的特征 ({len(results['selected_features'])}个):")
        for i, feat in enumerate(results['selected_features'], 1):
            print(f"   {i}. {feat}")

        print("\n" + "=" * 70)
        print("分析完成！")
        print("=" * 70)

    except Exception as e:
        print(f"\n程序执行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()