# 基于双频域边界校正的 RelShift 句级人机文本检测框架

给一篇人机混写的文档逐句标注作者（`human=0`、`machine=1`），并找出作者切换的位置。本仓库是 RelShift 的**边界校正版**：沿文档句序提取 DCT-II 高频重构和 Haar 小波细节两种频域特征，只用来校正相邻句的边界分数，不改动共享句表示。

![框架图](figures/framework.png)

## 框架

| 模块 | 做法 |
|---|---|
| A 规则预处理与逐句编码 | NFC 与空白规范化，URL、邮箱替换为 `URL`、`EMAIL`，每个数字字符替换为 `0`（`delexicalized`）。`bert-base-uncased` 逐句编码，掩码均值池化，长句无损分块后取平均，得到 `H ∈ R^{L×768}`。 |
| B 篇内中心化与门控融合 | 相对残差 `r_i = h_i − mean(H)`；`g_i = sigmoid(W_g[h_i; r_i] + b_g)`，`z_i = LayerNorm(g_i ⊙ Proj_h(h_i) + (1 − g_i) ⊙ Proj_r(r_i))`。 |
| C 解耦双频域边界校正 | 在 `sg(H) = h.detach()` 上沿句序做高频 DCT-II 重构和双对齐平均 Haar 细节，各取相邻句绝对差，拼成 1536 维，经零初始化、无偏置的线性层（1536→2，新增 3,072 个参数）得到校正量 `Δℓ^spec`。 |
| D 预测头与训练目标 | 节点头 `Linear 768→2`；边界头 `MLP [z_i; z_{i+1}; |z_i − z_{i+1}|; z_i ⊙ z_{i+1}] 3072→768→2`，输出 `ℓ^edge = ℓ^base + Δℓ^spec`。训练损失 `L = L_node + 0.1·L_SupCon + 0.5·L_boundary`（边界类别均衡交叉熵，篇内 SupCon τ=0.1）。 |
| E M3 与 M4 双出口 | M3 逐句 argmax。M4 在节点分数和校正后的边界分数上做联合动态规划，要求两类标签都出现、允许多次切换；解码参数 `(λ_dp, γ)` 只用外折训练分区内的四折内层 OOF 选定，再冻结用于外折。 |

频域分支只读 `h.detach()`，梯度不经它回传到 BERT；边界损失仍经语义边界头正常训练共享编码器。校正层零初始化，训练开始时模型与无频域版完全一致。

代码入口：频域特征 [`spectral.py`](relshift_spectral_boundary/src/aigtd/spectral.py)，模型与损失 [`relshift_model.py`](relshift_spectral_boundary/src/aigtd/relshift_model.py)，DP 解码 [`dp_decoder.py`](relshift_spectral_boundary/src/aigtd/dp_decoder.py)，训练 [`run_relshift.py`](relshift_spectral_boundary/scripts/run_relshift.py)，嵌套标定 [`run_stage2c_nested.py`](relshift_spectral_boundary/scripts/run_stage2c_nested.py)。

## 结果

AIGTD 有标签训练集中的 News 子集（471 篇、4,056 句），冻结的分组五折（News-5Fold），训练种子 200408。各折最佳权重在对应留出折的预测拼接后计算指标，单位 %。

| 版本 | 阶段 | Accuracy | Macro-P | Macro-R | Macro-F1 | Switch F1 | DocEM |
|---|---|---:|---:|---:|---:|---:|---:|
| 无频域对照 | M3 | 93.59 | 93.22 | 92.57 | 92.88 | 66.39 | 62.21 |
| 固定 DCT＋Haar（加到共享表示） | M3 | 92.65 | 92.50 | 91.17 | 91.77 | 64.25 | 57.96 |
| **边界校正 DCT＋Haar** | M3 | **94.08** | **93.88** | **92.99** | **93.41** | **68.07** | **64.54** |
| 固定 DCT＋Haar | M4 | 93.32 | 93.09 | 92.08 | 92.55 | 66.72 | 61.78 |
| **边界校正 DCT＋Haar** | M4 | **94.58** | **94.42** | **93.55** | **93.96** | **70.29** | **67.30** |

- 把频域特征直接加进共享句表示会掉分（92.88 → 91.77）；只让它校正边界分数则提升到 93.41，M4 联合解码后为 93.96。
- 完整指标见 [`results/metrics_all.csv`](results/metrics_all.csv)，M4 及各解码消融见 [`results/boundary_spectral_NESTED_SUMMARY.json`](results/boundary_spectral_NESTED_SUMMARY.json)。
- **结论范围**：单个训练种子、News 有监督五折验证。每折的留出集同时用于早停选轮，因此是验证成绩而非测试成绩；跨种子稳定性、跨域和官方测试集表现均未验证。

## 复现

本仓库不含原始数据和模型权重。

1. 把课程数据 `AIGTD_train_sampled_5000.json` 放在仓库根目录（SHA-256 `d1582a6ea75ce1000403be376a1cbd69ee34df9e2efcdf1c4849beadd9b8495a`，加载时会校验）。
2. 把 `bert-base-uncased` 下载到 `models/bert-base-uncased/`（离线加载）。
3. 安装依赖并运行（参考环境：Python 3.10、CUDA 12.4、单张 A10、FP32）：

```bash
pip install -r requirements.txt
bash run_boundary_spectral.sh 200408 delexicalized
```

脚本依次完成 M3 五个外折（30 轮上限、patience 8）、最佳折选择、20 条内折训练和 M4 嵌套解码，结果写到 `outputs/`。中断后重跑同一命令会从断点续跑。A10 上 M3 五折约 1.5 小时，全部完成约 5.3 小时。

不加载真实数据和模型的 CPU 自检：

```bash
python relshift_spectral_boundary/scripts/run_relshift.py --selfcheck --output-dir /tmp/relshift_selfcheck
```

`data/splits/` 只含文档下标。划分按同 ID、共享长句和 Jaccard 相似度形成的连通分量整组分配，跨折共享 ID 与共享长句均为 0。
