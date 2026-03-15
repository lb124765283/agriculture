# SHARD - 温室数据异常检测

基于 Transformer + TCN 混合架构的时间序列异常检测框架。

## 功能特性

- **EnvGreenAE 模型**: Transformer 编码器 + TCN 解码器的自编码器架构
- **温室数据集**: 预处理的温室环境监测数据
- **通用数据转换器**: 支持多种数据格式和预处理策略
- **完整训练流程**: 包含噪声注入、模型训练、评估和可视化

## 快速开始

### 安装

```bash
pip install -e .
```

或直接安装依赖:

```bash
pip install -r requirements.txt
```

### 训练模型

```bash
python scripts/train.py --epochs 15 --plot_dir result/plots
```

参数说明:
- `--window_len`: 滑窗长度 (默认: 64)
- `--batch_size`: 训练批大小 (默认: 512)
- `--hidden_dim`: 隐藏层维度 (默认: 32)
- `--epochs`: 训练轮数 (默认: 100)
- `--lr`: 学习率 (默认: 0.001)
- `--threshold`: 异常阈值 (默认: 0.12)
- `--plot_dir`: 可视化图片保存目录

## 项目结构

```
shard/
├── shard/
│   ├── models/
│   │   ├── layers.py          # TCN, Attention, PositionalEncoding
│   │   └── env_green_ae.py    # EnvGreenAE 核心模型
│   ├── data/
│   │   ├── converter.py       # 通用数据格式转换器
│   │   ├── dataset.py         # 温室数据加载接口
│   │   └── greenhouse_data/   # 预处理数据 (.npy)
│   └── utils/
│       ├── metrics.py         # 异常分数、阈值、评估
│       ├── predict.py         # 批量推理
│       └── visualization.py   # 结果可视化
└── scripts/
    └── train.py               # 训练入口脚本
```

## 模型架构

**EnvGreenAE** 采用编码器-解码器结构:

- **编码器**: Transformer Encoder (多头注意力)
- **解码器**: TCN (时间卷积网络) 
- **特点**: 位置编码、残差连接、权重归一化

## 训练策略

- **噪声注入**: 训练时动态注入随机区间高斯噪声(放大3倍)
- **优化器**: Adam
- **损失函数**: MSE (均方误差)

## 评估指标

- Accuracy: 准确率
- Precision: 精确率
- Recall: 召回率
- F1 Score: F1分数

## 可视化

训练完成后自动生成每个特征维度的对比图:
- 真实值 vs 预测值
- 异常分数曲线
- 真实标签 vs 预测标签
