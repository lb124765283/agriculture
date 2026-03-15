"""EnvGreenAE - Transformer 编码器 + TCN+Attention 解码器自编码器"""

import torch
import torch.nn as nn

from shard.models.layers import (
    InputAttention,
    PositionalEncoding,
    TemporalConvNet,
)


class EnvGreenAE(nn.Module):
    """环境温室异常检测自编码器

    架构：Transformer 编码器 + TCN+Attention 解码器，
    通过重构误差进行多维时间序列异常检测。

    Args:
        input_dim: 输入特征维度
        hidden_dim: 隐藏层维度
        nhead: Transformer 多头注意力头数
        num_layers: Transformer 编码器层数
        n_window: 滑窗长度
        tcn_layer: TCN 解码循环次数
    """

    def __init__(self, input_dim, hidden_dim, nhead, num_layers, n_window, tcn_layer=3):
        super().__init__()

        self.n_window = n_window
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.tcn_layer = tcn_layer

        # 位置编码
        self.pos_encoder = PositionalEncoding(input_dim, 0.1, n_window)

        # --- 编码器 ---
        self.encoder_fc = nn.Linear(input_dim, hidden_dim)
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=32,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        # --- 解码器 ---
        self.decoder_fc = nn.Linear(input_dim, hidden_dim)
        self.decoder_attn = InputAttention(2 * hidden_dim, n_window, n_window)
        self.decoder_tcn = TemporalConvNet(
            2 * hidden_dim, (2 * hidden_dim, hidden_dim), kernel_size=7,
        )
        self.decoder_rec = nn.Linear(2 * hidden_dim, hidden_dim)

        # 输出映射
        self.output_fc = nn.Sequential(
            nn.Linear(input_dim + hidden_dim, input_dim),
        )

    def encode(self, x):
        """编码器：位置编码 → 线性映射 → Transformer Encoder

        Args:
            x: (seq_len, batch_size, input_dim)
        Returns:
            memory: (seq_len, batch_size, hidden_dim)
        """
        x = self.pos_encoder(x)
        x = self.encoder_fc(x)
        return self.transformer_encoder(x)

    def decode(self, x, memory):
        """解码器：TCN + Attention 迭代解码

        Args:
            x: (seq_len, batch_size, input_dim)
            memory: (seq_len, batch_size, hidden_dim)
        Returns:
            output: (batch_size, seq_len, input_dim)
        """
        x = x.permute(1, 0, 2)       # → (batch, seq, input_dim)
        memory = memory.permute(1, 0, 2)  # → (batch, seq, hidden_dim)
        x_r = x.clone()
        x = self.decoder_fc(x)

        for _ in range(self.tcn_layer):
            memory_r = memory.clone()
            feat = torch.cat((x, memory), dim=2).permute(0, 2, 1)  # (batch, 2*hidden, seq)
            attn = self.decoder_attn(feat, feat).unsqueeze(2).repeat(1, 1, self.n_window)
            feat = attn * feat
            memory = self.decoder_tcn(feat).permute(0, 2, 1)
            memory = torch.cat((memory_r, memory), dim=2)
            memory = self.decoder_rec(memory)

        memory = torch.cat((x_r, memory), dim=2)
        return self.output_fc(memory)

    def predict(self, x):
        """推理接口（无噪声）

        Args:
            x: (batch_size, seq_len, input_dim)
        Returns:
            output: (batch_size, seq_len, input_dim)
        """
        x = x.permute(1, 0, 2)
        memory = self.encode(x)
        return self.decode(x, memory)

    def forward(self, x, noise):
        """训练前向传播（带噪声注入）

        Args:
            x: (batch_size, seq_len, input_dim)
            noise: (batch_size, seq_len, input_dim)
        Returns:
            output: (batch_size, seq_len, input_dim)
        """
        x = x + noise
        x = x.permute(1, 0, 2)
        memory = self.encode(x)
        return self.decode(x, memory)
