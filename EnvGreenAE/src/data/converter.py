"""通用数据格式转换器：将不同数据源统一转换为模型所需的滑窗格式"""

from typing import NamedTuple, Optional, Union

import numpy as np
import pandas as pd
from pathlib import Path


class DataBundle(NamedTuple):
    """统一的模型数据格式"""

    train_windows: np.ndarray  # (n_train, window_len, n_features)
    test_windows: np.ndarray   # (n_test, window_len, n_features)
    test_labels: np.ndarray    # (n_test, window_len, 1)


class DataConverter:
    """通用数据格式转换器

    将不同格式的原始数据源（CSV、NPY、DataFrame）统一转换为
    模型所需的滑窗格式 ``(samples, window_len, features)``。

    Args:
        window_len: 滑窗长度
        normalize: 是否进行 z-score 归一化
        train_ratio: 按比例划分时训练集占比
    """

    def __init__(self, window_len: int = 64, normalize: bool = True, train_ratio: float = 0.7):
        self.window_len = window_len
        self.do_normalize = normalize
        self.train_ratio = train_ratio
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ #
    #                          数据加载
    # ------------------------------------------------------------------ #

    def load_csv(self, path: Union[str, Path], **kwargs) -> np.ndarray:
        """从 CSV 文件加载数据，返回 (timesteps, features) 的 ndarray"""
        df = pd.read_csv(str(path), dtype=float, **kwargs)
        return df.to_numpy()

    def load_npy(self, path: Union[str, Path]) -> np.ndarray:
        """从 NPY 文件加载数据"""
        return np.load(str(path))

    def load_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """从 DataFrame 加载数据"""
        return df.to_numpy(dtype=float)

    # ------------------------------------------------------------------ #
    #                          核心转换管线
    # ------------------------------------------------------------------ #

    def normalize_data(self, train: np.ndarray, test: np.ndarray) -> tuple:
        """z-score 归一化（基于训练集统计量）

        Returns:
            (train_norm, test_norm, mean, std)
        """
        mean = np.mean(train, axis=0)
        std = np.std(train, axis=0)
        std[std == 0] = 1.0  # 防止除零
        self._mean = mean
        self._std = std
        return (train - mean) / std, (test - mean) / std, mean, std

    def build_windows(self, data: np.ndarray) -> np.ndarray:
        """将 (timesteps, features) 构建为滑窗格式 (samples, window_len, features)"""
        windows = []
        for i in range(data.shape[0] - self.window_len + 1):
            windows.append(data[i:i + self.window_len, :])
        return np.array(windows)

    # ------------------------------------------------------------------ #
    #                           划分策略
    # ------------------------------------------------------------------ #

    def split_by_ratio(self, data: np.ndarray, labels: Optional[np.ndarray] = None) -> DataBundle:
        """按比例划分训练/测试集，再构建滑窗

        Args:
            data: (timesteps, features) 原始数据
            labels: (timesteps, 1) 标签，可选
        """
        split_idx = int(self.train_ratio * len(data))
        train_raw = data[:split_idx]
        test_raw = data[split_idx:]

        if self.do_normalize:
            train_raw, test_raw, _, _ = self.normalize_data(train_raw, test_raw)

        train_windows = self.build_windows(train_raw)
        test_windows = self.build_windows(test_raw)

        if labels is not None:
            test_labels = self.build_windows(labels[split_idx:])
        else:
            test_labels = np.zeros((test_windows.shape[0], self.window_len, 1))

        return DataBundle(train_windows, test_windows, test_labels)

    def split_by_label(self, data: np.ndarray, labels: np.ndarray) -> DataBundle:
        """按异常标签划分：正常窗口归训练集，含异常窗口归测试集

        Args:
            data: (timesteps, features) 已归一化或原始数据
            labels: (timesteps, 1) 标签
        """
        if self.do_normalize:
            data, _, _, _ = self.normalize_data(data, data)

        data_windows = self.build_windows(data)
        label_windows = self.build_windows(labels)

        train_list = []
        test_list = []
        test_label_list = []

        for i in range(len(data_windows)):
            if label_windows[i].sum() > 0:
                test_list.append(data_windows[i])
                test_label_list.append(label_windows[i])
            else:
                train_list.append(data_windows[i])

        return DataBundle(
            train_windows=np.array(train_list),
            test_windows=np.array(test_list),
            test_labels=np.array(test_label_list),
        )

    # ------------------------------------------------------------------ #
    #                       一站式转换接口
    # ------------------------------------------------------------------ #

    def convert(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        split_mode: str = "ratio",
    ) -> DataBundle:
        """一站式转换：原始数据 → 归一化 → 滑窗 → 划分

        Args:
            data: (timesteps, features) 原始时间序列
            labels: (timesteps, 1) 标签，可选
            split_mode: ``"ratio"`` 按比例 | ``"label"`` 按异常标签
        """
        if split_mode == "label":
            if labels is None:
                raise ValueError("split_mode='label' 需要提供 labels 参数")
            return self.split_by_label(data, labels)
        return self.split_by_ratio(data, labels)

    # ------------------------------------------------------------------ #
    #                     预构建数据加载（NPY）
    # ------------------------------------------------------------------ #

    def load_prebuilt(self, data_root: Union[str, Path], prefix: str = "") -> DataBundle:
        """加载已处理好的 NPY 滑窗文件

        期望文件名格式: ``{prefix}train.npy``, ``{prefix}test.npy``,
        ``{prefix}test_label.npy``

        Args:
            data_root: 数据目录路径
            prefix: 文件名前缀，如 ``"1"`` → ``train1.npy``
        """
        root = Path(data_root)
        train = np.load(root / f"train{prefix}.npy")
        test = np.load(root / f"test{prefix}.npy")
        test_label = np.load(root / f"test_label{prefix}.npy")
        return DataBundle(train, test, test_label)
