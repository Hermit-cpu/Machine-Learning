import numpy as np
import scipy.signal as signal
import os
import glob
import re
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
sns.set(font='SimHei')                        # 设置 seaborn 的字体为黑体


def load_eeg_data(file_content):
    """从文件内容中加载EEG数据"""
    # 将文本内容分割成行并转换为浮点数
    lines = file_content.strip().split('\n')
    eeg_data = [float(line) for line in lines if line.strip()]
    return np.array(eeg_data)


def bandpass_filter(eeg_data, fs=100, lowcut=0.5, highcut=30, order=4):
    """
    对EEG信号进行带通滤波

    参数:
    - eeg_data: 原始EEG信号
    - fs: 采样频率 (Hz)
    - lowcut: 低频截止频率 (Hz)
    - highcut: 高频截止频率 (Hz)
    - order: 滤波器阶数

    返回:
    - filtered_data: 滤波后的信号
    """
    # 创建带通滤波器
    nyquist = 0.5 * fs  # 奈奎斯特频率
    low = lowcut / nyquist
    high = highcut / nyquist

    # 设计巴特沃斯带通滤波器
    b, a = signal.butter(order, [low, high], btype='band')

    # 应用滤波器（使用filtfilt实现零相位滤波）
    filtered_data = signal.filtfilt(b, a, eeg_data)

    return filtered_data


def save_filtered_data(filtered_data, output_file):
    """保存滤波后的数据到txt文件（单位：微伏μV）"""

    filtered_data_uv = filtered_data * 1e6
    
    # 将数据格式化为科学计数法，每行一个数值
    formatted_data = [f"{value:.8e}" for value in filtered_data_uv]

    # 写入文件
    with open(output_file, 'w') as f:
        f.write('\n'.join(formatted_data))

    print(f"滤波后的数据已保存到: {output_file}")
    print(f"数据点数: {len(filtered_data)}")
    print(f"单位: 微伏 (μV)")


def process_person_files(file_list, output_file, sampling_rate=100, low_cutoff=0.5, high_cutoff=30, filter_order=4):
    """
    处理一个人的所有EEG文件（5个文件合并处理）
    
    参数:
    - file_list: 该人的所有文件路径列表
    - output_file: 输出文件路径
    - 其他参数同bandpass_filter
    """
    print(f"读取 {len(file_list)} 个文件并合并...")
    
    all_data = []
    
    # 读取所有文件并合并
    for i, input_file in enumerate(file_list, 1):
        try:
            with open(input_file, 'r') as f:
                file_content = f.read()
            
            eeg_data = load_eeg_data(file_content)
            all_data.append(eeg_data)
            print(f"  [{i}/{len(file_list)}] {os.path.basename(input_file)}: {len(eeg_data)} 个数据点")
            
        except FileNotFoundError:
            print(f"错误: 找不到文件 {input_file}")
            return None
        except Exception as e:
            print(f"读取文件时出错 {input_file}: {str(e)}")
            return None
    
    # 合并所有数据
    merged_data = np.concatenate(all_data)
    
    print(f"\n合并完成!")
    print(f"总数据点数: {len(merged_data)}")
    print(f"采样率: {sampling_rate} Hz")
    print(f"持续时间: {len(merged_data) / sampling_rate:.2f} 秒 ({len(merged_data) / sampling_rate / 60:.2f} 分钟)")
    print(f"应用 {low_cutoff}-{high_cutoff} Hz 带通滤波器...")

    # 应用带通滤波器
    filtered_eeg = bandpass_filter(
        merged_data,
        fs=sampling_rate,
        lowcut=low_cutoff,
        highcut=high_cutoff,
        order=filter_order
    )

    print("滤波完成!")
    print(f"原始信号统计:")
    print(f"  均值: {np.mean(merged_data):.6e}")
    print(f"  标准差: {np.std(merged_data):.6e}")
    print(f"  最大值: {np.max(merged_data):.6e}")
    print(f"  最小值: {np.min(merged_data):.6e}")

    print(f"\n滤波后信号统计 (微伏 μV):")
    print(f"  均值: {np.mean(filtered_eeg) * 1e6:.6e}")
    print(f"  标准差: {np.std(filtered_eeg) * 1e6:.6e}")
    print(f"  最大值: {np.max(filtered_eeg) * 1e6:.6e}")
    print(f"  最小值: {np.min(filtered_eeg) * 1e6:.6e}")

    # 保存滤波后的数据
    save_filtered_data(filtered_eeg, output_file)

    return filtered_eeg


def extract_person_id_and_part(filename):
    """
    从文件名中提取人员ID和Part编号
    例如: SC4001E0_EEGFpz_Cz_Part_1_of_5.txt -> ('SC4001E0', 1)
    """
    basename = os.path.basename(filename)
    # 提取人员ID
    person_id = basename.split('_')[0]
    
    # 提取Part编号
    try:
        # 查找 Part_ 后面的数字
        match = re.search(r'Part_(\d+)_of', basename)
        if match:
            part_num = int(match.group(1))
        else:
            part_num = 0
    except:
        part_num = 0
    
    return person_id, part_num


def group_files_by_person(txt_files):
    """
    将文件按人员ID分组，并在每组内按Part编号排序
    返回: {person_id: [sorted_file_list]}
    """
    # 按人员ID分组
    person_groups = defaultdict(list)
    
    for file_path in txt_files:
        person_id, part_num = extract_person_id_and_part(file_path)
        person_groups[person_id].append((file_path, part_num))
    
    # 对每个人的文件按Part编号排序
    sorted_groups = {}
    for person_id, files in person_groups.items():
        # 按part_num排序
        sorted_files = sorted(files, key=lambda x: x[1])
        # 只保留文件路径
        sorted_groups[person_id] = [f[0] for f in sorted_files]
    
    return sorted_groups


def main():
    # 设置参数
    sampling_rate = 100  # Hz
    low_cutoff = 0.5  # Hz
    high_cutoff = 30  # Hz
    filter_order = 4  # 滤波器阶数
    
    # 设置输入和输出目录
    input_dir = "D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠正常组\\正常组数据"
    output_dir = "D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠正常组\\正常组滤波数据"
    
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有.txt文件
    txt_files = glob.glob(os.path.join(input_dir, "*.txt"))
    
    if not txt_files:
        print(f"错误: 在目录 {input_dir} 中没有找到.txt文件")
        return
    
    # 按人员ID分组并排序
    person_groups = group_files_by_person(txt_files)
    
    total_files = len(txt_files)
    total_persons = len(person_groups)
    
    print(f"找到 {total_files} 个文件")
    print(f"识别出 {total_persons} 个人的数据")
    print("=" * 60)
    
    # 显示每个人的文件数量
    print("\n各人员的文件数量:")
    for person_id in sorted(person_groups.keys()):
        print(f"  {person_id}: {len(person_groups[person_id])} 个文件")
    print("=" * 60)
    
    # 批量处理每个人的数据
    success_count = 0
    fail_count = 0
    
    for idx, (person_id, person_files) in enumerate(sorted(person_groups.items()), 1):
        print(f"\n处理第 {idx}/{total_persons} 个人: {person_id}")
        print("=" * 60)
        
        # 显示该人的所有文件（按Part排序后）
        print("文件列表（按Part排序）:")
        for i, file_path in enumerate(person_files, 1):
            _, part_num = extract_person_id_and_part(file_path)
            print(f"  [{i}] Part {part_num}: {os.path.basename(file_path)}")
        
        # 构造输出文件名
        output_file = os.path.join(output_dir, f"{person_id}_merged_filtered.txt")
        
        # 处理该人的所有文件（合并后滤波）
        try:
            filtered_data = process_person_files(
                person_files,
                output_file,
                sampling_rate=sampling_rate,
                low_cutoff=low_cutoff,
                high_cutoff=high_cutoff,
                filter_order=filter_order
            )
            if filtered_data is not None:
                success_count += 1
            else:
                fail_count += 1
        except Exception as e:
            print(f"处理文件时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            fail_count += 1
    
    # 打印总结
    print("\n" + "=" * 60)
    print(f"批量处理完成!")
    print(f"成功: {success_count} 个人")
    print(f"失败: {fail_count} 个人")
    print(f"输出目录: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    # 运行主函数
    filtered_data = main()