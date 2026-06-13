import pandas as pd
import os
import glob
import re
import warnings

warnings.filterwarnings('ignore')


def extract_subject_id_from_filename(filename):
    """
    从文件名中提取受试者ID
    支持格式：
    """
    # 提取数字部分
    match = re.search(r'(\d{4})', filename)
    if match:
        return match.group(1)
    return None


def find_matching_files(time_dir, freq_dir):
    """
    在时域和频域文件夹中查找匹配的文件
    返回匹配的文件对列表 [(time_file, freq_file, subject_id)]
    """
    # 查找时域特征文件
    time_pattern = os.path.join(time_dir, '*features*.txt')
    time_files = glob.glob(time_pattern)

    # 查找频域特征文件（频带功率文件）
    freq_pattern = os.path.join(freq_dir, '*.txt')
    freq_files = glob.glob(freq_pattern)

    # 创建文件映射字典
    time_dict = {}
    for time_file in time_files:
        subject_id = extract_subject_id_from_filename(os.path.basename(time_file))
        if subject_id:
            time_dict[subject_id] = time_file

    freq_dict = {}
    for freq_file in freq_files:
        subject_id = extract_subject_id_from_filename(os.path.basename(freq_file))
        if subject_id:
            freq_dict[subject_id] = freq_file

    # 找到匹配的文件对
    matched_pairs = []
    for subject_id in time_dict:
        if subject_id in freq_dict:
            matched_pairs.append((time_dict[subject_id], freq_dict[subject_id], subject_id))
        else:
            print(f"警告: 未找到受试者 {subject_id} 的频域特征文件")

    return matched_pairs


def read_time_domain_file(time_file_path):
    """
    读取时域特征文件（制表符分隔）
    """
    try:
        # 读取文件，分隔符为制表符
        df_time = pd.read_csv(time_file_path, sep='\t', engine='python')

        # 清理列名，去除可能存在的空格和引号
        df_time.columns = df_time.columns.str.strip().str.replace('"', '')

        # 标准化列名
        column_mapping = {
            'Segment': 'Segment',
            'Start': 'Start_Time',
            'Start Time(s)': 'Start_Time',
            'Start_Time(s)': 'Start_Time',
            'Start_Time': 'Start_Time',
            'End': 'End_Time',
            'End Time(s)': 'End_Time',
            'End_Time(s)': 'End_Time',
            'End_Time': 'End_Time',
            'ZeroCrossingRate': 'ZeroCrossingRate',
            '"ZeroCrossingRate': 'ZeroCrossingRate',
            'LineLength': 'LineLength',
            '"LineLength': 'LineLength',
            'Line Length': 'LineLength',
            'Mean': 'Mean',
            'Std': 'Std',
            'Skewness': 'Skewness',
            'Kurtosis': 'Kurtosis',
            'RMS': 'RMS',
            'HjorthActivity': 'HjorthActivity',
            'Hjorth Activity': 'HjorthActivity',
            'HjorthMobility': 'HjorthMobility',
            'Hjorth Mobility': 'HjorthMobility',
            'HjorthComplexity': 'HjorthComplexity',
            'Hjorth Complexity': 'HjorthComplexity'
        }

        # 重命名列
        df_time = df_time.rename(columns=lambda x: column_mapping.get(x, x))

        # 确保Segment列是整数类型
        if 'Segment' in df_time.columns:
            df_time['Segment'] = df_time['Segment'].astype(int)

        print(f"  成功读取时域特征文件，共 {len(df_time)} 行，{len(df_time.columns)} 列")
        return df_time
    except Exception as e:
        print(f"  读取时域特征文件时出错: {e}")
        # 尝试其他可能的格式
        try:
            # 尝试用空格分隔
            df_time = pd.read_csv(time_file_path, sep='\s+', engine='python')
            df_time.columns = df_time.columns.str.strip().str.replace('"', '')
            print(f"  使用空格分隔成功读取时域特征文件")
            return df_time
        except Exception as e2:
            print(f"  再次尝试读取时域特征文件时出错: {e2}")
            return None


def read_freq_domain_file(freq_file_path):
    """
    读取频域特征文件（频带功率文件，逗号分隔）
    """
    try:
        # 尝试读取CSV文件（逗号分隔）
        df_freq = pd.read_csv(freq_file_path)

        # 清理列名，去除可能存在的空格
        df_freq.columns = df_freq.columns.str.strip()

        # 标准化列名
        column_mapping = {
            'Segment': 'Segment',
            'Start Time(s)': 'Start_Time',
            'Start_Time(s)': 'Start_Time',
            'Start Time': 'Start_Time',
            'End Time(s)': 'End_Time',
            'End_Time(s)': 'End_Time',
            'End Time': 'End_Time',
            'Delta Power': 'Delta_Power',
            'Delta_Power': 'Delta_Power',
            'Theta Power': 'Theta_Power',
            'Theta_Power': 'Theta_Power',
            'Alpha Power': 'Alpha_Power',
            'Alpha_Power': 'Alpha_Power',
            'Beta Power': 'Beta_Power',
            'Beta_Power': 'Beta_Power',
            'Gamma Power': 'Gamma_Power',
            'Gamma_Power': 'Gamma_Power',
            'Approximate Entropy': 'Approximate_Entropy',
            'Approximate_Entropy': 'Approximate_Entropy'
        }

        # 重命名列
        df_freq = df_freq.rename(columns=lambda x: column_mapping.get(x, x))

        # 确保Segment列是整数类型
        if 'Segment' in df_freq.columns:
            df_freq['Segment'] = df_freq['Segment'].astype(int)

        print(f"  成功读取频域特征文件，共 {len(df_freq)} 行，{len(df_freq.columns)} 列")
        return df_freq
    except Exception as e:
        print(f"  读取频域特征文件时出错: {e}")
        return None


def calculate_new_features(df_freq):
    """
    计算新的频域特征
    Alpha_Theta_Ratio = Alpha / Theta
    Delta_Beta_Ratio = Delta / Beta
    Delta_Theta_Ratio = Delta / Theta
    """
    try:
        # 添加小常数避免除零错误
        epsilon = 1e-10

        # 计算新的特征
        df_freq['Alpha_Theta_Ratio'] = df_freq['Alpha_Power'] / (df_freq['Theta_Power'] + epsilon)
        df_freq['Delta_Beta_Ratio'] = df_freq['Delta_Power'] / (df_freq['Beta_Power'] + epsilon)
        df_freq['Delta_Theta_Ratio'] = df_freq['Delta_Power'] / (df_freq['Theta_Power'] + epsilon)

        print(f"  成功计算3个新特征")
        return df_freq
    except Exception as e:
        print(f"  计算新特征时出错: {e}")
        return df_freq


def merge_and_reorganize_features(df_time, df_freq):
    """
    合并时域和频域特征，并重新组织列顺序（不包含标签）
    """
    try:
        # 确保两个DataFrame都有Segment列
        if 'Segment' not in df_time.columns or 'Segment' not in df_freq.columns:
            print("  错误: 缺少Segment列")
            return None

        # 基于Segment列进行合并
        merged_df = pd.merge(df_time, df_freq, on='Segment', how='inner')

        # 处理重复的时间列，保留Segment和时间列
        cols_to_drop = ['Start_Time_y', 'End_Time_y']
        
        for col in cols_to_drop:
            if col in merged_df.columns:
                merged_df = merged_df.drop(columns=[col])
        
        # 重命名保留的时间列
        if 'Start_Time_x' in merged_df.columns:
            merged_df = merged_df.rename(columns={'Start_Time_x': 'Start_Time'})
        if 'End_Time_x' in merged_df.columns:
            merged_df = merged_df.rename(columns={'End_Time_x': 'End_Time'})

        print(f"  成功合并特征，合并后共 {len(merged_df)} 行，{len(merged_df.columns)} 列")

        # 基本信息列
        basic_cols = ['Segment', 'Start_Time', 'End_Time']
        
        # 时域特征列
        time_feature_cols = ['ZeroCrossingRate', 'LineLength', 'Mean', 'Std', 'Skewness', 
                            'Kurtosis', 'RMS', 'HjorthActivity', 'HjorthMobility', 'HjorthComplexity']

        # 频域特征列（删除Gamma_Power）
        freq_feature_cols = ['Delta_Power', 'Theta_Power', 'Alpha_Power', 'Beta_Power',
                             'Approximate_Entropy']

        # 新增频域特征列
        new_freq_feature_cols = ['Alpha_Theta_Ratio', 'Delta_Beta_Ratio', 'Delta_Theta_Ratio']

        # 构建最终列顺序（不包含标签）
        final_columns = basic_cols + time_feature_cols + freq_feature_cols + new_freq_feature_cols

        # 确保所有列都存在
        final_columns = [col for col in final_columns if col in merged_df.columns]

        # 重新排列列的顺序
        reorganized_df = merged_df[final_columns].copy()

        print(f"  重新组织列顺序，共 {len(reorganized_df.columns)} 列")
        return reorganized_df
    except Exception as e:
        print(f"  合并和重新组织特征时出错: {e}")
        return None


def read_label_file(label_file_path):
    """
    读取标签文件
    """
    try:
        labels = []
        with open(label_file_path, 'r') as f:
            lines = f.readlines()
            
            # 查找表头
            start_line = 0
            for i, line in enumerate(lines):
                if 'onset' in line.lower() or 'description' in line.lower():
                    start_line = i + 1
                    break
            
            # 读取标签数据
            for line in lines[start_line:]:
                line = line.strip()
                if not line:
                    continue
                
                # 尝试不同的分隔符
                if '\t' in line:
                    parts = line.split('\t')
                elif ',' in line:
                    parts = line.split(',')
                else:
                    parts = line.split()
                
                if len(parts) >= 4:
                    try:
                        onset = float(parts[0].strip())
                        end = float(parts[1].strip())
                        description = parts[3].strip()
                        
                        labels.append({
                            'onset': onset,
                            'end': end,
                            'description': description
                        })
                    except ValueError:
                        continue
        
        print(f"  成功读取标签文件，共 {len(labels)} 个标签")
        return labels
    except Exception as e:
        print(f"  读取标签文件时出错: {e}")
        return None


def merge_labels_and_filter(merged_df, labels):
    """
    合并标签并过滤无效的睡眠阶段
    """
    # 需要过滤的阶段
    stages_to_filter = ['Sleep stage 4', 'Sleep stage ?', 'Movement time', 'Unscored', '4', '?']
    
    # 睡眠阶段映射
    sleep_stage_mapping = {
        'Sleep stage W': 'W',
        'Sleep stage 1': '1',
        'Sleep stage 2': '2',
        'Sleep stage 3': '3',
        'Sleep stage R': 'R'
    }
    
    # 为每个segment匹配标签
    sleep_stages = []
    valid_indices = []
    
    for idx, row in merged_df.iterrows():
        seg_start = row['Start_Time']
        matched = False
        
        for label in labels:
            if label['onset'] <= seg_start < label['end']:
                stage_desc = label['description']
                
                # 检查是否需要过滤
                if any(stage in stage_desc for stage in stages_to_filter):
                    matched = True
                    break
                
                # 查找有效的睡眠阶段
                found_stage = None
                for key, value in sleep_stage_mapping.items():
                    if key in stage_desc:
                        found_stage = value
                        break
                
                if found_stage:
                    sleep_stages.append(found_stage)
                    valid_indices.append(idx)
                
                matched = True
                break
    
    # 过滤数据并添加标签
    if len(valid_indices) > 0:
        filtered_df = merged_df.iloc[valid_indices].copy()
        filtered_df['Sleep_Stage'] = sleep_stages
        
        print(f"  标签合并完成: 原始 {len(merged_df)} 行，过滤后 {len(filtered_df)} 行")
        return filtered_df
    else:
        print(f"  警告: 没有有效的数据")
        return None


def process_single_subject(time_file, freq_file, label_file, subject_id, output_dir):
    """
    处理单个受试者的数据：合并时域、频域特征，然后合并标签并过滤
    """
    print(f"\n处理受试者 {subject_id}:")
    print(f"  时域文件: {os.path.basename(time_file)}")
    print(f"  频域文件: {os.path.basename(freq_file)}")
    print(f"  标签文件: {os.path.basename(label_file)}")

    # 1. 读取时域特征文件
    df_time = read_time_domain_file(time_file)
    if df_time is None:
        return False

    # 2. 读取频域特征文件（频带功率）
    df_freq = read_freq_domain_file(freq_file)
    if df_freq is None:
        return False

    # 3. 计算新的频域特征
    df_freq = calculate_new_features(df_freq)

    # 4. 合并时域和频域特征
    merged_df = merge_and_reorganize_features(df_time, df_freq)
    if merged_df is None:
        return False

    # 5. 读取标签文件
    labels = read_label_file(label_file)
    if labels is None or len(labels) == 0:
        return False
    
    # 6. 合并标签并过滤无效数据
    final_df = merge_labels_and_filter(merged_df, labels)
    if final_df is None:
        return False

    # 7. 删除Segment、Start_Time和End_Time列
    cols_to_drop = ['Segment', 'Start_Time', 'End_Time']
    for col in cols_to_drop:
        if col in final_df.columns:
            final_df = final_df.drop(columns=[col])
    
    print(f"  已删除时间相关列，剩余 {len(final_df.columns)} 列特征")
    
    # 8. 保存为Excel文件
    output_file = os.path.join(output_dir, f"Subject_{subject_id}_merged_features.xlsx")
    final_df.to_excel(output_file, index=False)

    print(f"  结果已保存到: {output_file}")
    print(f"  最终数据形状: {final_df.shape}")

    # 同时保存为CSV格式
    csv_file = os.path.join(output_dir, f"Subject_{subject_id}_merged_features.csv")
    final_df.to_csv(csv_file, index=False)
    print(f"  同时保存为CSV格式: {csv_file}")

    return True


def find_matching_files_with_labels(time_dir, freq_dir, label_dir):
    """
    查找时域、频域和标签文件的匹配
    返回: [(time_file, freq_file, label_file, subject_id)]
    """
    # 查找时域特征文件
    time_pattern = os.path.join(time_dir, '*features*.txt')
    time_files = glob.glob(time_pattern)

    # 查找频域特征文件（频带功率）
    freq_pattern = os.path.join(freq_dir, '*.txt')
    freq_files = glob.glob(freq_pattern)
    
    # 查找标签文件
    label_pattern = os.path.join(label_dir, '*.txt')
    label_files = glob.glob(label_pattern)

    # 创建文件映射字典
    time_dict = {}
    for time_file in time_files:
        subject_id = extract_subject_id_from_filename(os.path.basename(time_file))
        if subject_id:
            time_dict[subject_id] = time_file

    freq_dict = {}
    for freq_file in freq_files:
        subject_id = extract_subject_id_from_filename(os.path.basename(freq_file))
        if subject_id:
            freq_dict[subject_id] = freq_file
    
    label_dict = {}
    for label_file in label_files:
        subject_id = extract_subject_id_from_filename(os.path.basename(label_file))
        if subject_id:
            label_dict[subject_id] = label_file

    # 找到三个文件都匹配的受试者
    matched_triplets = []
    for subject_id in time_dict:
        if subject_id in freq_dict and subject_id in label_dict:
            matched_triplets.append((time_dict[subject_id], freq_dict[subject_id], 
                                   label_dict[subject_id], subject_id))
        else:
            if subject_id not in freq_dict:
                print(f"警告: 受试者 {subject_id} 缺少频域文件")
            if subject_id not in label_dict:
                print(f"警告: 受试者 {subject_id} 缺少标签文件")

    return matched_triplets


def batch_process_subjects(time_dir, freq_dir, label_dir, output_dir):
    """
    批量处理多个受试者：合并时域、频域特征，然后合并标签并过滤
    """
    print("=" * 70)
    print("时域、频域特征合并与标签匹配程序")
    print(f"时域特征文件夹: {time_dir}")
    print(f"频域特征文件夹: {freq_dir}")
    print(f"标签文件夹: {label_dir}")
    print(f"输出文件夹: {output_dir}")
    print("=" * 70)

    # 创建输出文件夹
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"\n创建输出文件夹: {output_dir}")

    # 查找匹配的文件
    matched_triplets = find_matching_files_with_labels(time_dir, freq_dir, label_dir)

    if not matched_triplets:
        print(f"\n错误: 未找到匹配的文件")
        return

    print(f"\n找到 {len(matched_triplets)} 个完整匹配的受试者")

    # 统计信息
    success_count = 0
    fail_count = 0

    # 批量处理文件
    for idx, (time_file, freq_file, label_file, subject_id) in enumerate(matched_triplets, 1):
        print(f"\n进度: [{idx}/{len(matched_triplets)}]")

        # 处理单个受试者
        success = process_single_subject(time_file, freq_file, label_file, subject_id, output_dir)

        if success:
            success_count += 1
        else:
            fail_count += 1

        print("-" * 70)

    # 打印总结
    print("\n" + "=" * 70)
    print("批量处理完成！")
    print(f"成功处理: {success_count} 个受试者")
    print(f"处理失败: {fail_count} 个受试者")
    print(f"结果保存在: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    # 参数设置
    TIME_DOMAIN_DIR = "D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠障碍组\\睡眠障碍时域特征"  # 时域特征文件夹路径
    FREQ_DOMAIN_DIR = "D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠障碍组\\睡眠障碍频带功率"  # 频域特征文件夹路径（频带功率）
    LABEL_DIR = "D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠障碍组\\睡眠障碍标签"  # 标签文件夹路径
    OUTPUT_DIR = "D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠障碍组\\最终数据"  # 输出文件夹路径

    # 执行批量处理
    batch_process_subjects(TIME_DOMAIN_DIR, FREQ_DOMAIN_DIR, LABEL_DIR, OUTPUT_DIR)