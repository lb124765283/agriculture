"""可视化模块：异常检测结果绘图"""

from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt


def plot_result(
    real: np.ndarray,
    pred: np.ndarray,
    score: np.ndarray,
    real_label: np.ndarray,
    pred_label: np.ndarray,
    length: int = 500,
    save_dir: Optional[str] = None,
):
    """绘制异常检测结果对比图

    对每个特征维度绘制两个子图：
    - 上方: 真实值(蓝) vs 预测值(红)，蓝色填充标注真实标签
    - 下方: 异常分数(绿)，红色填充标注预测标签

    Args:
        real: (timesteps, features) 真实数据
        pred: (timesteps, features) 预测数据
        score: (timesteps, features) 异常分数
        real_label: (timesteps,) 真实标签
        pred_label: (timesteps,) 预测标签
        length: 绘制的时间步数
        save_dir: 图片保存目录，为 None 则显示
    """
    length = min(length, len(real))

    for i in range(real.shape[1]):
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6, 2))
        ax1.set_ylabel("Value")
        ax2.set_ylabel("Score")
        ax1.set_title(f"Dimension = {i}")

        ax1.plot(real[:length, i], linewidth=0.2, label="True", color="blue")
        ax1.plot(pred[:length, i], linewidth=0.2, label="Pred", color="red")

        ax2.plot(score[:length, i], linewidth=0.2, color="g")

        ax1l = ax1.twinx()
        ax1l.plot(real_label[:length], "--", linewidth=0.3, color="b", alpha=0.5)
        ax1l.fill_between(np.arange(length), real_label[:length], color="b", alpha=0.3)

        pl = pred_label[:length]
        ax2l = ax2.twinx()
        ax2l.plot(pl, "--", linewidth=0.3, color="r", alpha=0.5)
        ax2l.fill_between(np.arange(length), pl, color="r", alpha=0.3)

        ax1.legend(loc="upper left")
        plt.tight_layout()

        if save_dir is not None:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path / f"dim_{i}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()
