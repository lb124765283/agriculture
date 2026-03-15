#!/usr/bin/env python3
"""EnvGreenAE 训练脚本（温室数据异常检测）

用法示例:
    python scripts/train.py --window_len 64 --epochs 15
    python scripts/train.py --epochs 30 --hidden_dim 64
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as torch_data
from tqdm.auto import tqdm

# 将项目根目录加入 sys.path 以便 import shard
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from shard.models import EnvGreenAE
from shard.data import get_dataset
from shard.utils.predict import batch_predict
from shard.utils.metrics import evaluate_anomaly_detection
from shard.utils.visualization import plot_result


def parse_args():
    parser = argparse.ArgumentParser(description="EnvGreenAE 温室数据训练")
    parser.add_argument("--data_root", type=str, default=None,
                        help="数据根目录（默认使用包内 greenhouse_data/）")
    parser.add_argument("--window_len", type=int, default=48, help="滑窗长度")
    parser.add_argument("--batch_size", type=int, default=512, help="训练批大小")
    parser.add_argument("--hidden_dim", type=int, default=32, help="隐藏层维度")
    parser.add_argument("--nhead", type=int, default=8, help="注意力头数")
    parser.add_argument("--num_layers", type=int, default=3, help="Transformer 层数")
    parser.add_argument("--tcn_layer", type=int, default=3, help="TCN 解码循环次数")
    parser.add_argument("--epochs", type=int, default=200, help="训练轮数")
    parser.add_argument("--lr", type=float, default=0.0008, help="学习率")
    parser.add_argument("--threshold", type=float, default=0.1, help="异常阈值")
    parser.add_argument("--device", type=str, default="cuda",
                        help="训练设备 (cuda/cpu)")
    parser.add_argument("--save_path", type=str, default="result/model.pth",
                        help="模型保存路径")
    parser.add_argument("--plot_dir", type=str, default=None,
                        help="可视化图片保存目录（为空则直接显示）")
    return parser.parse_args()


def add_noise(inputs: torch.Tensor, seq_len: int, input_dim: int) -> torch.Tensor:
    """动态随机区间噪声注入

    策略：在随机位置注入随机长度的高斯噪声（放大 3 倍）
    """
    batch = inputs.size(0)
    noise = np.zeros((batch, seq_len, input_dim))
    span = np.random.randint(16)
    if span > 0:
        span_start = np.random.randint(seq_len - span)
        noise_val = np.random.randn(batch * span * input_dim).reshape(batch, span, input_dim)
        noise[:, span_start:span_start + span, :] += noise_val * 3
    return torch.tensor(noise, dtype=torch.float32).to(inputs.device)


def train(args):
    # ---- 数据加载 ----
    print(f"加载温室数据集, 窗口长度: {args.window_len}")
    bundle = get_dataset(args.window_len, args.data_root)
    train_windows = bundle.train_windows
    test_windows = bundle.test_windows
    test_labels = bundle.test_labels
    print(f"训练集: {train_windows.shape}, 测试集: {test_windows.shape}, "
          f"测试标签: {test_labels.shape}")

    seq_len = train_windows.shape[1]
    input_dim = train_windows.shape[2]

    # ---- 构建 DataLoader ----
    np.random.shuffle(train_windows)
    x_tensor = torch.tensor(train_windows, dtype=torch.float32)
    data_loader = torch_data.DataLoader(
        torch_data.TensorDataset(x_tensor),
        batch_size=args.batch_size,
        shuffle=True,
    )

    # ---- 模型初始化 ----
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = EnvGreenAE(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        nhead=args.nhead,
        num_layers=args.num_layers,
        n_window=seq_len,
        tcn_layer=args.tcn_layer,
    ).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # ---- 训练循环 ----
    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        n_batches = 0
        pbar = tqdm(data_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for (inputs,) in pbar:
            inputs = inputs.to(device)
            noise = add_noise(inputs, seq_len, input_dim)

            optimizer.zero_grad()
            outputs = model(inputs, noise)
            loss = criterion(outputs, inputs)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.6f}")

        avg_loss = epoch_loss / n_batches
        print(f"Epoch [{epoch + 1}/{args.epochs}], Avg Loss: {avg_loss:.10f}")

    # ---- 保存模型 ----
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"模型已保存至: {save_path}")

    # ---- 评估 ----
    print("开始评估...")
    train_pred = batch_predict(model, train_windows)
    test_pred = batch_predict(model, test_windows)

    results = evaluate_anomaly_detection(
        test_windows, test_pred, test_labels,
        threshold=args.threshold,
    )
    print(f"Accuracy: {results['accuracy']:.4f}  "
          f"Precision: {results['precision']:.4f}  "
          f"Recall: {results['recall']:.4f}  "
          f"F1: {results['f1']:.4f}")

    # ---- 可视化 ----
    plot_result(
        results["real_data"],
        results["pred_data"],
        results["pred_score_feat"],
        results["real_label"],
        results["pred_label"],
        save_dir=args.plot_dir,
    )


if __name__ == "__main__":
    args = parse_args()
    train(args)
