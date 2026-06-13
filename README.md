# **EEG睡眠质量分类研究项目**

## **项目概述**

本项目是一个基于脑电信号的睡眠质量分类系统，通过数据挖掘技术对正常睡眠和睡眠障碍的脑电信号进行分析和分类。项目实现了完整的数据处理流程，包括数据预处理、特征工程、特征融合、模型构建和评估。

## **项目结构**

```tex
EEG-Sleep-Quality-Classification
# 源代码目录
CourseDesign
│   ├── 数据滤波.py         # EEG数据预处理与滤波
│   ├── 计算频带功率.py     # 频域特征提取
│   ├── 计算时域特征.py     # 时域特征提取
│   ├── 合并特征标签.py     # 特征融合与数据集构建
│   ├── 随机森林.py         # 随机森林分类模型
│   └── SVM.py              # SVM分类模型
└── README.md               # 项目说明文档
```



## **数据集信息**

### **数据集来源**

- Sleep-EDF Database Expanded

- **数据获取链接**：[Sleep-EDF Database Expanded v1.0.0](https://www.physionet.org/content/sleep-edfx/1.0.0/)

- **数据格式**：脑电信号文本文件（.txt格式），采样率100Hz

### **数据集结构**

```tex
数据集根目录/
├── 睡眠正常组/
│   ├── 正常组数据/         # 原始EEG文件
│   ├── 正常组滤波数据/     # 滤波后数据
│   ├── 正常组时域特征/     # 时域特征文件
│   ├── 正常组频带功率/     # 频域特征文件
│   ├── 正常组标签/         # 睡眠阶段标签
│   └── 最终数据/           # 合并后的特征数据集
└── 睡眠障碍组/
    ├── 睡眠障碍数据/       # 原始EEG文件
    ├── 睡眠障碍滤波数据/   # 滤波后数据
    ├── 睡眠障碍时域特征/   # 时域特征文件
    ├── 睡眠障碍频带功率/   # 频域特征文件
    ├── 睡眠障碍标签/       # 睡眠阶段标签
    └── 最终数据/           # 合并后的特征数据集
```



## **环境要求**

### **Python版本**

- Python 3.12

### **依赖包**

```tex
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
scikit-learn>=0.24.0
matplotlib>=3.4.0
seaborn>=0.11.0
imbalanced-learn>=0.8.0
numba>=0.53.0
openpyxl>=3.0.0
```



### **安装方式**

```bash

pip install numpy pandas scipy scikit-learn matplotlib seaborn imbalanced-learn numba openpyxl
```



## **使用方法**

### **1. 数据准备**

将原始EEG数据放置在相应目录中

确保文件命名符合规范

准备睡眠阶段标签文件

### **2. 运行顺序**

按照以下顺序执行各模块：

```bash
# 步骤1: 数据预处理与滤波
python CourseDesign/数据滤波.py

# 步骤2: 频域特征提取
python CourseDesign/计算频带功率.py

# 步骤3: 时域特征提取
python CourseDesign/计算时域特征.py

# 步骤4: 特征融合与数据集构建
python CourseDesign/合并特征标签.py

# 步骤5: 模型训练与评估
python CourseDesign/随机森林.py
python CourseDesign/SVM.py
```

## **各模块说明**

### **1. 数据滤波模块**

**文件**: `CourseDesign/数据滤波.py`
**功能**: EEG信号带通滤波（0.5-30Hz）
**输入**: 原始EEG文本文件
**输出**: 滤波后的EEG信号文件
**主要参数**:

- 采样率: 100 Hz
- 滤波器类型: 巴特沃斯带通滤波器
- 滤波范围: 0.5-30 Hz
- 滤波器阶数: 4阶

### **2. 频域特征提取模块**

**文件**: `CourseDesign/计算频带功率.py`
**功能**: 计算EEG信号各频带功率和近似熵
**特征输出**:

- Delta (0.5-4 Hz) 功率
- Theta (4-8 Hz) 功率
- Alpha (8-13 Hz) 功率
- Beta (13-30 Hz) 功率
- Gamma (30-50 Hz) 功率
- 近似熵 (Approximate Entropy)

### **3. 时域特征提取模块**

**文件**: `CourseDesign/计算时域特征.py`
**功能**: 提取EEG信号时域统计特征
**特征输出**:

- 均值、标准差、偏度、峰度
- 过零率 (Zero Crossing Rate)
- 线长 (Line Length)
- Hjorth参数 (Activity, Mobility, Complexity)
- 均方根 (RMS)

### **4. 特征融合模块**

**文件**: `CourseDesign/合并特征标签.py`
**功能**: 合并时域和频域特征，匹配睡眠阶段标签
**输出**: 包含所有特征和标签的Excel/CSV文件
**衍生特征**:

- Alpha/Theta 功率比
- Delta/Beta 功率比
- Delta/Theta 功率比

### **5. 分类模型模块**

**文件1**: `CourseDesign/随机森林.py`
**特点**:

- 集成学习方法
- 特征重要性分析
- 处理类别不平衡（SMOTE-ENN）
- 超参数优化

**文件2**: `CourseDesign/SVM.py`
**特点**:

- 支持向量机分类
- 核函数: RBF
- 单变量特征选择
- 概率输出

## **结果输出**

### **模型性能指标**

运行后将在控制台显示：

- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1分数
- ROC AUC值
- 混淆矩阵

### **可视化结果**

程序将自动生成并显示以下图表：

1. 特征重要性排序图
2. 模型性能对比条形图
3. ROC曲线
4. 混淆矩阵热力图
5. 特征相关性热图

## **参数调整建议**

### **针对数据量调整**

1. **小数据集**：
   - 减少随机森林的树数量（n_estimators=100）
   - 使用更少的特征（k=10）
   - 增加交叉验证折数
2. **大数据集**：
   - 启用并行计算（n_jobs=-1）
   - 增加树深度（max_depth=15）
   - 使用更多特征（k=20）

### **针对不平衡数据**

1. 尝试不同的重采样方法：
   - SMOTE（过采样）
   - SMOTE-ENN（组合采样）
   - 调整类别权重（class_weight='balanced'）

## **扩展与改进**

### **1. 添加新特征**

在相应特征提取模块中添加新的特征计算函数：

- 小波变换特征
- 熵相关特征（样本熵、排列熵）
- 同步性特征（相干性、相位同步）

### **2. 集成深度学习模型**

可以添加：

- CNN（卷积神经网络）用于自动特征提取
- LSTM（长短期记忆网络）用于时序分析
- Transformer模型用于长期依赖建模


