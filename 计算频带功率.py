import numpy as np
from scipy import signal
import os
import glob
from numba import jit
import warnings
warnings.filterwarnings('ignore')
from multiprocessing import  cpu_count
from multiprocessing.pool import ThreadPool
import time


def read_eeg_data(filename):
    """读取EEG数据文件"""
    try:
        # 尝试使用numpy快速读取
        data = np.loadtxt(filename)
    except:
        # 如果失败则使用原方法
        with open(filename, 'r') as f:
            data = [float(line.strip()) for line in f if line.strip()]
        data = np.array(data)
    return data


def calculate_band_power(data, fs, band_limits):
    """计算频带功率"""
    nperseg = min(256, len(data))
    
    # 计算功率谱密度
    freqs, psd = signal.welch(data, fs, nperseg=nperseg, noverlap=nperseg//2)

    # 向量化计算所有频带功率
    band_powers = {}
    for band_name, (low, high) in band_limits.items():
        idx = np.logical_and(freqs >= low, freqs <= high)
        if np.any(idx):
            band_power = np.trapezoid(psd[idx], freqs[idx])
        else:
            band_power = 0.0
        band_powers[band_name] = band_power

    return band_powers


@jit(nopython=True, fastmath=True)
def _compute_phi_numba(U, m, r):
    """
    使用Numba JIT加速的phi计算
    去除parallel避免类型推断问题
    """
    N = len(U)
    n_patterns = N - m + 1
    phi_sum = 0.0
    
    # 计算每个模式的相似度
    for i in range(n_patterns):
        count = 0
        
        # 计算与所有模式的最大距离
        for j in range(n_patterns):
            # 计算Chebyshev距离(最大距离)
            max_dist = 0.0
            for k in range(m):
                dist = abs(U[i+k] - U[j+k])
                if dist > max_dist:
                    max_dist = dist
            
            # 统计相似模式数量
            if max_dist <= r:
                count += 1
        
        # 计算C(i)
        C = float(count) / float(n_patterns)
        if C > 0:
            phi_sum += np.log(C)
    
    return phi_sum / float(n_patterns)


def approximate_entropy(U, m=2, r=None):
    """
    计算近似熵 (Approximate Entropy) - Numba加速版本
    
    参数:
    U: 时间序列
    m: 嵌入维度 (通常为2)
    r: 相似度阈值 (通常为0.2*std)
    """
    U = np.asarray(U, dtype=np.float64)
    
    if r is None:
        r = 0.2 * np.std(U)
    
    try:
        phi_m = _compute_phi_numba(U, m, r)
        phi_m1 = _compute_phi_numba(U, m + 1, r)
        result = abs(phi_m1 - phi_m)
        return result
    except Exception as e:
        # 打印错误信息便于调试
        print(f"  警告: 近似熵计算出错: {e}")
        import traceback
        traceback.print_exc()
        return 0.0


def process_segment(args):
    """处理单个分段 - 用于并行处理"""
    seg_idx, segment_data, fs, bands, segment_duration, verbose = args
    
    # 计算各频带功率
    band_powers = calculate_band_power(segment_data, fs, bands)
    
    # 计算近似熵
    apen = approximate_entropy(segment_data)
    
    # 存储结果
    result = {
        'Segment': seg_idx + 1,
        'Start_Time': seg_idx * segment_duration,
        'End_Time': (seg_idx + 1) * segment_duration,
        'Delta_Power': band_powers['Delta'],
        'Theta_Power': band_powers['Theta'],
        'Alpha_Power': band_powers['Alpha'],
        'Beta_Power': band_powers['Beta'],
        'Gamma_Power': band_powers['Gamma'],
        'Approximate_Entropy': apen
    }
    
    # 打印当前段结果(可选)
    if verbose:
        print(f"Segment {seg_idx + 1} ({seg_idx * segment_duration}-{(seg_idx + 1) * segment_duration}s):")
        print(f"  Delta (0.5-4Hz): {band_powers['Delta']:.6e}")
        print(f"  Theta (4-8Hz): {band_powers['Theta']:.6e}")
        print(f"  Alpha (8-13Hz): {band_powers['Alpha']:.6e}")
        print(f"  Beta (13-30Hz): {band_powers['Beta']:.6e}")
        print(f"  Gamma (>30Hz): {band_powers['Gamma']:.6e}")
        print(f"  Approximate Entropy: {apen:.6f}")
        print("-" * 50)
    
    return result


def calculate_eeg_features(eeg_data, fs=100, segment_duration=30, use_parallel=True, verbose=True):
    """
    主函数：计算EEG特征

    参数:
    eeg_data: EEG数据数组
    fs: 采样频率 (Hz)
    segment_duration: 分段时长 (秒)
    use_parallel: 是否使用并行处理
    verbose: 是否打印详细信息
    """
    # 频带定义
    bands = {
        'Delta': (0.5, 4),
        'Theta': (4, 8),
        'Alpha': (8, 13),
        'Beta': (13, 30),
        'Gamma': (30, fs / 2)
    }

    # 每段样本点数
    samples_per_segment = segment_duration * fs

    # 计算总段数
    n_segments = len(eeg_data) // samples_per_segment
    
    if verbose:
        print(f"  总段数: {n_segments}, 使用并行处理: {use_parallel}")

    # 准备所有分段的参数
    segment_args = []
    for seg_idx in range(n_segments):
        start_idx = seg_idx * samples_per_segment
        end_idx = start_idx + samples_per_segment
        segment_data = eeg_data[start_idx:end_idx]
        segment_args.append((seg_idx, segment_data, fs, bands, segment_duration, False))  # 并行时不打印详细信息

    # 并行或串行处理
    if use_parallel and n_segments > 1:
        # 使用线程池代替进程池
        num_threads = min(cpu_count(), n_segments)
        if verbose:
            print(f"  使用 {num_threads} 个线程并行处理(Numba加速)...")
        
        with ThreadPool(processes=num_threads) as pool:
            results = pool.map(process_segment, segment_args)
    else:
        # 串行处理
        results = []
        for args in segment_args:
            # 串行时显示详细信息
            args = (*args[:-1], verbose)
            result = process_segment(args)
            results.append(result)

    return results


def save_results_to_file(results, output_file='eeg_features_results.txt'):
    """将结果保存到文件"""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(
            "Segment,Start_Time(s),End_Time(s),Delta_Power,Theta_Power,Alpha_Power,Beta_Power,Gamma_Power,Approximate_Entropy\n")
        for result in results:
            f.write(f"{result['Segment']},{result['Start_Time']},{result['End_Time']},"
                    f"{result['Delta_Power']:.6e},{result['Theta_Power']:.6e},"
                    f"{result['Alpha_Power']:.6e},{result['Beta_Power']:.6e},"
                    f"{result['Gamma_Power']:.6e},{result['Approximate_Entropy']:.6f}\n")
    print(f"Results saved to {output_file}")


def process_single_file(input_file, fs, segment_duration, output_dir, use_parallel=True):
    """处理单个EEG文件 """
    try:
        start_time = time.time()
        
        # 1. 读取EEG数据
        print(f"\n正在处理文件: {os.path.basename(input_file)}")
        eeg_data = read_eeg_data(input_file)
        print(f"  数据读取完成，总样本数: {len(eeg_data)}")
        print(f"  总时长: {len(eeg_data) / fs:.2f} 秒")

        # 2. 计算EEG特征
        print(f"  开始计算每{segment_duration}秒的EEG特征...")
        results = calculate_eeg_features(eeg_data, fs, segment_duration, use_parallel=use_parallel, verbose=False)

        # 3. 生成输出文件名
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = os.path.join(output_dir, f"{base_name}_features.txt")

        # 4. 保存结果
        save_results_to_file(results, output_file)
        
        elapsed_time = time.time() - start_time
        print(f"  处理完成，耗时: {elapsed_time:.2f} 秒")

        return True, len(results)

    except Exception as e:
        print(f"  处理文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return False, 0


# 主程序
if __name__ == "__main__":
    # 参数设置
    FS = 100  # 采样频率 100Hz
    SEGMENT_DURATION = 30  # 每30秒计算一次
    INPUT_DIR = 'D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠障碍组\\睡眠障碍滤波数据'  # 输入文件夹路径
    OUTPUT_DIR = 'D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠障碍组\\睡眠障碍频带功率'  # 输出文件夹路径
    USE_PARALLEL = True  # 是否使用并行处理(多核加速)

    print("=" * 70)
    print("EEG信号批量分析程序")
    print(f"采样频率: {FS} Hz")
    print(f"分段时长: {SEGMENT_DURATION} 秒")
    print(f"并行处理: {USE_PARALLEL} (CPU核心数: {cpu_count()})")
    print(f"输入文件夹: {INPUT_DIR}")
    print("=" * 70)

    # 创建输出文件夹
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"\n创建输出文件夹: {OUTPUT_DIR}")

    # 查找所有txt文件
    pattern = os.path.join(INPUT_DIR, '*.txt')
    txt_files = glob.glob(pattern)

    if not txt_files:
        print(f"\n错误：在 {INPUT_DIR} 中未找到任何txt文件")
    else:
        print(f"\n找到 {len(txt_files)} 个txt文件")
        print("=" * 70)

        # 统计信息
        success_count = 0
        fail_count = 0
        total_segments = 0
        start_time = time.time()

        # 批量处理文件
        for idx, txt_file in enumerate(txt_files, 1):
            print(f"\n进度: [{idx}/{len(txt_files)}]")
            success, segments = process_single_file(txt_file, FS, SEGMENT_DURATION, OUTPUT_DIR, USE_PARALLEL)

            if success:
                success_count += 1
                total_segments += segments
            else:
                fail_count += 1

            print("-" * 70)

        # 打印总结
        total_time = time.time() - start_time
        print("\n" + "=" * 70)
        print("批量处理完成！")
        print(f"成功处理: {success_count} 个文件")
        print(f"处理失败: {fail_count} 个文件")
        print(f"总分段数: {total_segments}")
        print(f"总耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
        if success_count > 0:
            print(f"平均每文件: {total_time/success_count:.2f} 秒")
        print(f"结果保存在: {OUTPUT_DIR}")
        print("=" * 70)