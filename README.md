# QC-EGNN: Quasi-Cyclic Equivariant GNN Decoder for [[72,12,6]] BB Codes

## 环境配置

```bash
pip install -r requirements.txt
```

无需 PyTorch Geometric，仅依赖标准 PyTorch。

---

## 代码结构

```
bb_decoder/
├── construct.py          BB码构造 & 准循环轨道标注
├── noise.py              比特翻转噪声模型 & 综合征计算
├── decoders/
│   ├── bp.py             Belief Propagation 基线解码器
│   ├── gnn.py            通用 GNN 解码器（无对称性利用）
│   └── qc_egnn.py        QC-EGNN 解码器（本文方法）
├── train.py              训练 GNN 和 QC-EGNN
├── evaluate.py           评估三种解码器 + 生成图表
├── requirements.txt
└── README.md
```

---

## 运行流程

### 第一步：验证码构造

```bash
cd bb_decoder
python construct.py
```

预期输出：
```
H_X shape : (36, 72)
H_Z shape : (36, 72)
Row weight H_X : [6, 6, 6, 6] …
Tanner graph edges : 216
Orbit counts : {0: 36, 1: 36, 2: 36, 3: 36, 4: 36, 5: 36}
construct.py  ✓
```

### 第二步：训练（约 10–20 分钟，CPU）

```bash
python train.py
```

训练完成后生成：
- `gnn_weights.pt`
- `qcgnn_weights.pt`
- `gnn_loss_history.npy`
- `qcgnn_loss_history.npy`

### 第三步：评估 & 生成图表

```bash
python evaluate.py
```

生成：
- `figures/fig1_logical_failure_rate.pdf`  逻辑错误率 vs 物理错误率
- `figures/fig2_training_loss.pdf`         训练损失曲线
- `figures/fig3_parameter_count.pdf`       参数量对比

---

## 关键超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `hidden_dim` | 64 | GNN 隐层维度 |
| `n_rounds` | 5 | 消息传递轮数 |
| `p_train` | 0.05 | 训练噪声率 |
| `n_epochs` | 60 | 训练轮数 |
| `batch_size` | 256 | 批大小 |

若需加速，可将 `n_epochs` 降至 30，或在有 GPU 时自动使用 CUDA。

---

## 方法简介

**BB码**（Bivariate Bicycle Code）[[72,12,6]] 定义在群 Z₆×Z₆ 上，
由多项式 a(x,y)=x³+y+y² 和 b(x,y)=y³+x+x² 生成。

**核心创新**：H_Z 的 Tanner 图在 Z₆×Z₆ 群作用下具有准循环对称性，
将 216 条边划分为 6 个等大轨道（各 36 条）。
QC-EGNN 为不同轨道分配独立的消息 MLP，实现等变消息传递，
在参数量与 Generic GNN 相近的前提下将对称性先验嵌入网络结构。
