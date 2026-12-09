# Deep Variational Fusion: Learning a Dynamic Modulation Prior for Zero-Shot Pansharpening

> 在已有 Pansharpening 方法输出的初始 HRMS 结果基础上，对每张测试样本做**样本级两阶段交替优化**，结合 MTF 退化模型与可学习权重网络，进一步提升光谱保真度与空间细节。

---

## 📁 项目结构

```
DVF/
├── src/                  # 核心源码
│   ├── model.py          # 网络架构（NewNet, FusionNet, UNet）
│   ├── psutils.py        # MTF退化模型与图像处理工具
│   ├── metrics.py        # 评估指标（PSNR, SSIM, SAM, ERGAS等）
│   └── utils_log.py      # 日志工具
├── train/
│   └── dvf_solver.py     # 求解脚本（降分辨率 / 全分辨率）
├── configs/              # 配置文件
│   ├── config_reduce.yaml
│   └── config_full.yaml
└── README.md
```

---

## 🚀 快速开始

```bash
# 自检（不需要数据和 GPU）
python train/dvf_solver.py --selftest

# 降分辨率数据
python train/dvf_solver.py --config configs/config_reduce.yaml

# 全分辨率数据
python train/dvf_solver.py --config configs/config_full.yaml

# 也可以直接用命令行参数（命令行优先于配置文件）
python train/dvf_solver.py --mode reduce --sensor WV3
```

---

## 🎯 核心算法

**两阶段交替优化：**

1. **初始化阶段**：固定 Xnet，用 Eq. (15) 训练调制网络 f_Θ
2. **交替优化阶段**（T 次迭代）：
   - **图像步**（Eq. 17–18）：固定 W_t 和 S_t，对 X 做一步梯度下降；P̃ = X ×₃ S_t 对 X 可导
   - **网络步**（Eq. 19）：固定 X，用 Adam 同时更新 Θ 和光谱响应 S
   - **光谱响应 S**：1×C 行向量（Eq. 5），实现在 `train/dvf_solver.py` 的 `SpectralResponse`，不属于调制网络 f_Θ 的参数

**损失函数：**
```
L = ||down(blur(X)) - Y||² + λ₁||X ×₃ S - P||² + λ₂||X - W ⊙ Xnet||²
```

**默认超参数**（与论文 Section 4 一致）：

| 参数 | 含义 | 取值 |
| --- | --- | --- |
| `lam_spat` | λ₁，空间保真项权重 | WV2/WV3: 0.001；QB: 0.002 |
| `lam_ddmp` | λ₂，DDMP 项权重 | 0.1 |
| `init_lr` | 初始化阶段学习率 | 5e-4 |
| `optw_lr` | β，交替阶段网络学习率 | 降分辨率 5e-4；全分辨率 1e-3 |
| `optX_lr` | α，图像步步长 | 0.5 |
| `init_epochs` / `train_epochs` | 初始化步数 / T | 6000 / 3000 |

---

## 📦 依赖

- PyTorch
- numpy, scipy, h5py
- pyyaml

---
