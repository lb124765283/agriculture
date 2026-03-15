"""数据加载模块：温室数据集加载接口"""

from pathlib import Path

from shard.data.converter import DataConverter, DataBundle

# 数据目录默认路径（包内 greenhouse_data/）
_DEFAULT_DATA_ROOT = Path(__file__).parent / "greenhouse_data"


def get_dataset(
    window_len: int = 64,
    data_root: str = None,
) -> DataBundle:
    """加载温室数据集并返回统一格式

    Args:
        window_len: 滑窗长度
        data_root: 数据根目录，默认使用包内 ``greenhouse_data/``

    Returns:
        DataBundle(train_windows, test_windows, test_labels)
    """
    root = Path(data_root) if data_root else _DEFAULT_DATA_ROOT
    converter = DataConverter(window_len=window_len)
    # 加载预构建的温室数据
    return converter.load_prebuilt(root, prefix="1")
