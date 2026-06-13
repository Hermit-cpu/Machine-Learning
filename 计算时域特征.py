import numpy as np
import os
from pathlib import Path
from scipy import stats
from typing import Dict, Tuple
import time


class TimeDomainFeatureExtractor:
    """高效的时域特征提取器"""
    
    def __init__(self, sampling_rate: int = 100, window_seconds: int = 30):
        """
        初始化特征提取器
        
        参数:
            sampling_rate: 采样频率 (Hz)
            window_seconds: 窗口长度 (秒)
        """
        self.sampling_rate = sampling_rate
        self.window_seconds = window_seconds
        self.window_size = sampling_rate * window_seconds  # 每帧采样点数
        
    def extract_features(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """
        提取8个时域特征
        
        参数:
            data: 输入信号数据，形状为 (n_samples,) 或 (n_channels, n_samples)
            
        返回:
            包含8个特征的字典，每个特征为数组 (n_frames,)
        """
        # 确保数据是一维的
        if data.ndim == 2:
            # 如果是多通道，这里假设每行是一个通道
            # 可以根据实际情况调整
            pass
        
        # 计算帧数
        n_samples = len(data)
        n_frames = n_samples // self.window_size
        
        # 重塑数据为帧
        truncated_data = data[:n_frames * self.window_size]
        frames = truncated_data.reshape(n_frames, self.window_size)
        
        # 初始化特征数组
        features = {
            'zero_crossing_rate': np.zeros(n_frames),
            'line_length': np.zeros(n_frames),
            'mean': np.zeros(n_frames),
            'std': np.zeros(n_frames),
            'skewness': np.zeros(n_frames),
            'kurtosis': np.zeros(n_frames),
            'rms': np.zeros(n_frames),
            'hjorth_activity': np.zeros(n_frames),
            'hjorth_mobility': np.zeros(n_frames),
            'hjorth_complexity': np.zeros(n_frames)
        }
        
        # 批量计算特征（向量化操作）
        # 1. 过零率 (Zero Crossing Rate)
        sign_changes = np.diff(np.sign(frames), axis=1)
        features['zero_crossing_rate'] = np.sum(sign_changes != 0, axis=1) / (self.window_size - 1)
        
        # 2. 线长 (Line Length)
        features['line_length'] = np.sum(np.abs(np.diff(frames, axis=1)), axis=1)
        
        # 3. 均值 (Mean)
        features['mean'] = np.mean(frames, axis=1)
        
        # 4. 标准差 (Standard Deviation)
        features['std'] = np.std(frames, axis=1, ddof=1)
        
        # 5. 偏度 (Skewness)
        features['skewness'] = stats.skew(frames, axis=1)
        
        # 6. 峰度 (Kurtosis)
        features['kurtosis'] = stats.kurtosis(frames, axis=1)
        
        # 7. 均方根 (RMS)
        features['rms'] = np.sqrt(np.mean(frames ** 2, axis=1))
        
        # 8. Hjorth 参数 (Activity, Mobility, Complexity)
        hjorth = self._calculate_hjorth_parameters(frames)
        features['hjorth_activity'] = hjorth['activity']
        features['hjorth_mobility'] = hjorth['mobility']
        features['hjorth_complexity'] = hjorth['complexity']
        
        return features
    
    def _calculate_hjorth_parameters(self, frames: np.ndarray) -> Dict[str, np.ndarray]:
        """
        计算 Hjorth 参数
        
        参数:
            frames: 数据帧 (n_frames, window_size)
            
        返回:
            包含 activity, mobility, complexity 的字典
        """
        # 计算一阶导数和二阶导数
        first_derivative = np.diff(frames, axis=1)
        second_derivative = np.diff(first_derivative, axis=1)
        
        # Activity (方差)
        activity = np.var(frames, axis=1, ddof=1)
        
        # Mobility
        mobility_numerator = np.var(first_derivative, axis=1, ddof=1)
        mobility = np.sqrt(mobility_numerator / (activity + 1e-10))
        
        # Complexity
        complexity_numerator = np.var(second_derivative, axis=1, ddof=1)
        complexity_mobility = np.sqrt(complexity_numerator / (mobility_numerator + 1e-10))
        complexity = complexity_mobility / (mobility + 1e-10)
        
        return {
            'activity': activity,
            'mobility': mobility,
            'complexity': complexity
        }
    
    def process_file(self, input_file: str, output_file: str) -> None:
        """
        处理单个txt文件
        
        参数:
            input_file: 输入文件路径
            output_file: 输出文件路径
        """
        print(f"处理文件: {input_file}")
        start_time = time.time()
        
        # 读取数据
        data = np.loadtxt(input_file)
        
        # 提取特征
        features = self.extract_features(data)
        
        # 保存特征到文件
        self._save_features(features, output_file)
        
        elapsed_time = time.time() - start_time
        print(f"完成! 用时: {elapsed_time:.2f}秒, 提取了 {len(features['mean'])} 帧特征")
        
    def _save_features(self, features: Dict[str, np.ndarray], output_file: str) -> None:
        """
        保存特征到txt文件
        
        参数:
            features: 特征字典
            output_file: 输出文件路径
        """
        # 创建输出目录
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
        
        # 组织特征数据
        n_frames = len(features['mean'])
        
        # 写入文件
        with open(output_file, 'w', encoding='utf-8') as f:
            # 写入表头
            header = ['Segment', 'Start_Time(s)', 'End_Time(s)', 
                     'ZeroCrossingRate', 'LineLength', 'Mean', 'Std', 
                     'Skewness', 'Kurtosis', 'RMS', 'HjorthActivity', 
                     'HjorthMobility', 'HjorthComplexity']
            f.write('\t'.join(header) + '\n')
            
            # 写入数据
            for i in range(n_frames):
                segment_num = i + 1
                start_time = i * self.window_seconds
                end_time = (i + 1) * self.window_seconds
                
                row = [
                    segment_num,
                    start_time,
                    end_time,
                    features['zero_crossing_rate'][i],
                    features['line_length'][i],
                    features['mean'][i],
                    features['std'][i],
                    features['skewness'][i],
                    features['kurtosis'][i],
                    features['rms'][i],
                    features['hjorth_activity'][i],
                    features['hjorth_mobility'][i],
                    features['hjorth_complexity'][i]
                ]
                f.write('\t'.join(map(str, row)) + '\n')
    
    def batch_process(self, input_dir: str, output_dir: str, 
                     input_pattern: str = '*.txt') -> None:
        """
        批量处理多个文件
        
        参数:
            input_dir: 输入文件夹路径
            output_dir: 输出文件夹路径
            input_pattern: 输入文件匹配模式
        """
        # 获取所有匹配的文件
        input_path = Path(input_dir)
        input_files = list(input_path.glob(input_pattern))
        
        if not input_files:
            print(f"警告: 在 {input_dir} 中没有找到匹配 {input_pattern} 的文件")
            return
        
        print(f"找到 {len(input_files)} 个文件待处理")
        print("=" * 60)
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        total_start_time = time.time()
        
        # 处理每个文件
        for i, input_file in enumerate(input_files, 1):
            print(f"\n[{i}/{len(input_files)}]", end=" ")
            
            # 生成输出文件名
            output_file = os.path.join(output_dir, 
                                      f"{input_file.stem}_features.txt")
            
            try:
                self.process_file(str(input_file), output_file)
            except Exception as e:
                print(f"错误: 处理文件 {input_file} 时出错: {str(e)}")
                continue
        
        total_elapsed_time = time.time() - total_start_time
        print("\n" + "=" * 60)
        print(f"批量处理完成! 总用时: {total_elapsed_time:.2f}秒")
        print(f"平均每个文件用时: {total_elapsed_time/len(input_files):.2f}秒")


def main():
    """主函数 - 示例用法"""
    
    # 初始化特征提取器
    extractor = TimeDomainFeatureExtractor(
        sampling_rate=100,    # 采样频率 100Hz
        window_seconds=30     # 每30秒为一帧
    )
    
    # 方式1: 处理单个文件
    # extractor.process_file(
    #     input_file='path/to/your/input.txt',
    #     output_file='path/to/your/output_features.txt'
    # )
    
    # 方式2: 批量处理（推荐）
    extractor.batch_process(
        input_dir='D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠障碍组\\睡眠障碍滤波数据',      # 输入文件夹路径
        output_dir='D:\\Microsoft Edge\\任务3-睡眠质量脑电Dataset\\任务3-睡眠质量脑电Dataset\\睡眠障碍组\\睡眠障碍时域特征',   # 输出文件夹路径
        input_pattern='*.txt'             # 文件匹配模式
    )


if __name__ == '__main__':
    main()
