"""预测工具模块：批量推理"""

import numpy as np
import torch


def ae_predictor(model, x: np.ndarray) -> np.ndarray:
    """单批次推理

    Args:
        model: EnvGreenAE 模型实例
        x: (batch_size, seq_len, features) numpy 数组

    Returns:
        output: (batch_size, seq_len, features) numpy 数组
    """
    model.eval()
    device = next(model.parameters()).device
    test_series = torch.tensor(x, dtype=torch.float32).to(device)
    with torch.no_grad():
        output = model.predict(test_series)
    return output.cpu().numpy()


def batch_predict(model, data: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """分批推理，避免显存溢出

    Args:
        model: EnvGreenAE 模型实例
        data: (n_samples, seq_len, features) 完整数据
        batch_size: 每批大小

    Returns:
        pred: (n_samples, seq_len, features) 预测结果
    """
    pred = []
    for i in range(0, data.shape[0], batch_size):
        actual_size = min(batch_size, data.shape[0] - i)
        pred_v = ae_predictor(model, data[i:i + actual_size, :, :])
        pred.append(pred_v)
    return np.concatenate(pred, axis=0)
