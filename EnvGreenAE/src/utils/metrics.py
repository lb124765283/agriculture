"""评估指标模块：异常分数计算、阈值确定、F1 评估"""

import math

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def get_score(raw: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """计算每个样本的 MSE 异常分数

    Args:
        raw: (n_samples, ...) 真实值
        pred: (n_samples, ...) 预测值

    Returns:
        scores: (n_samples,) 每个样本的 MSE
    """
    scores = []
    for i in range(raw.shape[0]):
        loss = (raw[i] - pred[i]) ** 2
        scores.append(np.mean(loss))
    return np.array(scores)


def get_threshold(raw: np.ndarray, pred: np.ndarray) -> float:
    """根据训练集重构误差自动确定异常阈值 (mean + std)"""
    scores = get_score(raw, pred)
    mean = np.mean(scores)
    threshold = mean + math.sqrt(np.mean((scores - mean) ** 2))
    return threshold


def get_test_score(raw: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """计算逐点逐特征的重构误差

    Args:
        raw: (n_samples, seq_len, features) 或 (n_samples, features)
        pred: 同上

    Returns:
        scores: 与输入同形状的误差矩阵
    """
    scores = []
    for i in range(raw.shape[0]):
        scores.append((raw[i] - pred[i]) ** 2)
    return np.array(scores)


def smooth(y: np.ndarray, box_pts: int = 1) -> np.ndarray:
    """滑动平均平滑"""
    box = np.ones(box_pts) / box_pts
    return np.convolve(y, box, mode="same")


def rebuild_data(window: np.ndarray) -> np.ndarray:
    """从滑窗格式还原为逐点数据（重叠区域取平均）

    Args:
        window: (batch_size, seq_len, features)

    Returns:
        data: (batch_size - seq_len + 1, features)
    """
    batch_size = window.shape[0]
    seq_len = window.shape[1]
    feature_num = window.shape[2]
    data = []
    for i in range(batch_size - seq_len + 1):
        feature_sum = np.zeros(feature_num)
        for j in range(seq_len):
            feature_sum += window[i + j, seq_len - j - 1, :]
        data.append(feature_sum / seq_len)
    return np.array(data)


def evaluate_anomaly_detection(
    test_windows: np.ndarray,
    test_pred: np.ndarray,
    test_labels: np.ndarray,
    threshold: float = 0.12,
    smooth_pts: int = 5,
) -> dict:
    """封装完整的异常检测评估流程

    Args:
        test_windows: (n_test, seq_len, features) 测试真实值
        test_pred: (n_test, seq_len, features) 模型预测值
        test_labels: (n_test, seq_len, 1) 测试标签
        threshold: 异常阈值
        smooth_pts: 平滑窗口大小

    Returns:
        dict: 包含 accuracy, precision, recall, f1, pred_score, pred_label 等
    """
    seq_len = test_windows.shape[1]
    feature_num = test_windows.shape[2]

    test_flat = test_windows.reshape(-1, feature_num)
    pred_flat = test_pred.reshape(-1, feature_num)
    label_flat = test_labels.reshape(-1, 1)

    test_score = get_test_score(test_flat, pred_flat)

    real_data = rebuild_data(test_flat.reshape(-1, seq_len, feature_num))
    pred_data = rebuild_data(pred_flat.reshape(-1, seq_len, feature_num))
    real_label = rebuild_data(label_flat.reshape(-1, seq_len, 1))

    pred_score_feat = rebuild_data(test_score.reshape(-1, seq_len, feature_num))
    pred_score = np.mean(pred_score_feat, axis=1)
    pred_score = smooth(pred_score, smooth_pts)

    pred_label = np.zeros_like(pred_score)
    pred_label[pred_score > threshold] = 1

    real_label_flat = real_label.reshape(-1)
    pred_label_flat = pred_label.reshape(-1)

    return {
        "accuracy": accuracy_score(real_label_flat, pred_label_flat),
        "precision": precision_score(real_label_flat, pred_label_flat, zero_division=0),
        "recall": recall_score(real_label_flat, pred_label_flat, zero_division=0),
        "f1": f1_score(real_label_flat, pred_label_flat, zero_division=0),
        "real_data": real_data,
        "pred_data": pred_data,
        "pred_score_feat": pred_score_feat,
        "pred_score": pred_score,
        "real_label": real_label_flat,
        "pred_label": pred_label_flat,
    }
