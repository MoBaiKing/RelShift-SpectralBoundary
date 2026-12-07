# RelShift + 冻结 Qwen 似然分支 + 双向频域边界校正：句级人机文本检测

给一篇人机混写的文档逐句标注作者（`human=0`、`machine=1`），并找出作者切换的位置。

本仓库是 RelShift 的当前版本，在 RoBERTa-large 句编码器之外加了一条**冻结 Qwen2.5-1.5B-Instruct 似然分支**。沿用双向 DCT/Haar 频域边界校正，用一个模型覆盖 Academic 与 News 两个领域。上一版（bert-base + 解耦双频域边界校正，News 五折）见提交 `9b7a0b4`。

```mermaid
flowchart LR
  S[文档的可见句子<br/>去词汇化] --> R[RoBERTa-large<br/>逐句均值池化 h]
  S --> Q[Qwen2.5-1.5B 冻结<br/>逐句 10 个似然统计 x]
  R --> G["相对残差门控<br/>z = LN(g·Proj_h(h) + (1−g)·Proj_r(h − mean h))"]
  G --> F["LMFusion<br/>z′ = z + σ(W[z;p])·p<br/>p = MLP([x; x − mean x])"]
  Q --> F
  F --> N[节点头 → 句级 logits]
  F --> B[边界头 MLP<br/>相邻句 a,b,|b−a|,a⊙b]
  R -. h.detach .-> D[双向 DCT/Haar<br/>4 个频带差分]
  D --> B
  F --> C[篇内 SupCon]
  N --> M[M3 argmax / M4 联合 DP 解码]
  B --> M
```

## 模型

| 模块 | 做法 |
|---|---|
| 句编码 | 规则预处理（URL、邮箱、数字去词汇化）。`roberta-large` 全参数微调，逐句掩码均值池化，长句无损分块后取平均，得到 `h ∈ R^1024`。 |
| 相对残差门控 | `r = h − mean_doc(h)`，`g = σ(W_g[h; r])`，`z = LN(g ⊙ Proj_h(h) + (1 − g) ⊙ Proj_r(r))`。 |
| **冻结 Qwen 似然分支** | `Qwen2.5-1.5B-Instruct` 冻结、bf16，不训练。按文档把可见句子按原顺序拼接，前面加 `<\|endoftext\|>`，每个 token 只看前文。每句统计 10 个量：平均、标准差、中位数和最大 token NLL，平均预测熵，NLL/熵比，平均 log 排名，top-1 与 top-10 命中比例，log token 数。 |
| **LMFusion** | `x` 先用训练集的均值和标准差标准化，然后 `p = MLP([x; x − mean_doc(x)])`（20→256→1024），`z′ = z + σ(W[z; p]) ⊙ p`。文档内去中心的一半表示“这句的似然特征在本文中是否异常”。MLP 末层零初始化，训练起点与无 Qwen 模型完全相同。新增 2,366,720 个参数。 |
| 双向频域边界校正 | 在 `h.detach()` 上沿句序取双向 DCT 与 Haar 细节，共 4 个频带、窗口 8。相邻句差分拼成 4096 维，经零初始化线性层（2×4096，8,192 个参数）加到边界 logits。梯度不经此路回传编码器。 |
| 头与损失 | 节点头 `1024→2`；边界头 `[a; b; \|b−a\|; a⊙b]` 4096→1024→2。`L = L_node + 0.1·L_SupCon + 0.5·L_boundary`，边界交叉熵按类别均衡，SupCon 的 τ=0.1。 |
| 解码 | M3 为逐句 argmax。M4 在节点分数和边界分数上做联合动态规划；`λ_dp ∈ {0.5, 1}`、切换惩罚 `∈ {0, 0.5}` 由验证集选定，本次选中 λ_dp=1、惩罚=0.5。 |

全模型共 367,183,108 个可训练参数，Qwen 的 1.5B 参数不训练。

## 数据与协议

- AIGTD 课程有标签数据 `AIGTD_train_sampled_5000.json`（5,000 篇）。按 BILHAS 式句级留出：保留 5–41 个空格分词的句子，按标签分层，以种子 42 划分为训练 45,082 / 验证 12,881 / 测试 6,441 句。冻结的坐标在 [`data/split/manifest.json`](data/split/manifest.json)，只有 `(doc_idx, sent_idx)`，加载时校验 SHA-256。
- 一个模型在两个领域的全部训练句上训练。同一篇文章可以跨分区；模型只看到当前角色可见的句子：训练时只有训练句，验证时为训练句加验证句，测试时为三者全部。
- **去重**：AIGTD 有重复文章，随机按句划分后，约 27% 的验证句和测试句与某个训练句文本相同（不计大小写和空白），且几乎总是同一标签。选轮和 M4 标定只用不重复的 9,384 个验证句。主结果报告去重测试句；含重复句的全量口径另列，便于与 BILHAS 对比。
- 训练：学习率 2e-5，每批 2 篇，最多 30 轮，patience 8，FP32 存储加 TF32 矩阵乘，AdamW 只对矩阵参数做权重衰减。测试集文本在检查点和解码设置冻结之后才读取，Qwen 测试特征也在那之后才计算。

## 结果（种子 42，单次运行）

最佳为第 12 轮，第 20 轮早停。Precision / Recall 以 machine 为正类；二分类时 Micro-F1 等于 Accuracy。

**全部测试句（6,441 句，含与训练句重复者，BILHAS 口径）**

| 方法 | Accuracy | Precision | Recall | Macro-F1 | Micro-F1 |
|---|---:|---:|---:|---:|---:|
| M3 | 0.9576 | 0.9644 | 0.9726 | 0.9519 | 0.9576 |
| **M4** | **0.9626** | **0.9680** | **0.9763** | **0.9575** | **0.9626** |

**去重测试句（4,678 句，主结果）**

| 方法 | Accuracy | Precision | Recall | Macro-F1 | Micro-F1 | Switch F1 |
|---|---:|---:|---:|---:|---:|---:|
| M3 | 0.9466 | 0.9563 | 0.9659 | 0.9380 | 0.9466 | 0.7010 |
| **M4** | **0.9532** | **0.9610** | **0.9709** | **0.9456** | **0.9532** | **0.7312** |

**News 子集（423 句）**：M4 的 Accuracy 0.9243，Macro-F1 0.9100。

- 完整报告：[`results/REPORT_seed42.md`](results/REPORT_seed42.md)。逐口径指标：[`results/test_metrics_seed42.csv`](results/test_metrics_seed42.csv)。逐轮验证曲线：[`results/HISTORY.json`](results/HISTORY.json)。
- 训练后 Qwen 融合层末层的权重范数从 0 增长到 3.17，频域校正权重从 0 增长到 0.19，两条分支都被用上了。
- **结论范围**：单个种子、单次划分。测试集真实切换点很少（全部 88 个，去重后 43 个），Switch F1 波动较大。与 BILHAS 的比较需确认对方使用相同划分。

**训练与消融的完整报告**（数据、方法、逐轮曲线、各口径指标、置信区间、运行记录）：[`reports/RelShift_Qwen_report_seed42.pdf`](reports/RelShift_Qwen_report_seed42.pdf)（Word 版 [`reports/RelShift_Qwen_report_seed42.docx`](reports/RelShift_Qwen_report_seed42.docx)）。

## 消融（种子 42，全部测试句 6,441 句）

每项只去掉一个组件，其余设置与完整模型相同。括号内为相对完整模型的 Accuracy 变化及按文档配对 bootstrap（2,000 次）的 95% 置信区间。

| 设置 | Accuracy | Precision | Recall | Macro-F1 | Micro-F1 |
|---|---:|---:|---:|---:|---:|
| **完整模型（M4）** | **0.9626** | 0.9680 | 0.9763 | 0.9575 | 0.9626 |
| 不用联合解码（M3） | 0.9576（−0.50 [−0.69, −0.31]） | 0.9644 | 0.9726 | 0.9519 | 0.9576 |
| 去掉 Qwen 分支 | 0.9581（−0.45 [−0.92, +0.00]） | 0.9585 | 0.9798 | 0.9521 | 0.9581 |
| 去掉 Qwen 文档去中心 | 0.9536（−0.90 [−1.36, −0.46]） | 0.9545 | 0.9773 | 0.9469 | 0.9536 |
| 去掉频域边界校正 | 0.9623（−0.03 [−0.48, +0.42]） | 0.9708 | 0.9729 | 0.9573 | 0.9623 |
| 去掉 SupCon | 0.9651（+0.25 [−0.16, +0.62]） | 0.9703 | 0.9777 | 0.9604 | 0.9651 |
| 去掉相对残差 | 0.9618（−0.08 [−0.54, +0.36]） | 0.9606 | 0.9833 | 0.9563 | 0.9618 |

联合解码和 Qwen 特征的文档内去中心有显著贡献。只用 Qwen 原始统计量反而低于不用 Qwen。频域校正、SupCon、相对残差在这个种子上没有显示出贡献（验证集上方向相同），需要多种子确认。去重测试句口径见报告。

## 复现

本仓库不含数据和模型权重。

1. 把 `AIGTD_train_sampled_5000.json` 放在仓库根目录（SHA-256 `d1582a6e…b8495a`，加载时会校验）。
2. 下载两个模型到 `models/`，离线加载并校验权重：
   - `FacebookAI/roberta-large`（revision `722cf37b1afa9454edce342e7895e588b6ff1d59`）→ `models/roberta-large/`
   - `Qwen/Qwen2.5-1.5B-Instruct`（revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`）→ `models/qwen2.5-1.5b-instruct/`
3. 安装依赖并运行（参考环境：Python 3.10、CUDA 12.4、单张 A10 24 GB）：

```bash
pip install -r requirements.txt
bash run.sh            # 完整模型
bash run.sh no_qwen    # 消融：no_qwen | no_lm_centering | no_spectral | no_supcon | no_relative_residual
```

脚本依次完成：Qwen 特征（train/val，各约 3 分钟）→ 训练 → M4 标定 → Qwen 测试特征 → 测试 → `outputs/seed42_<ablation>/REPORT.md`。中断后重跑同一命令会从断点续跑。A10 上每轮约 15.5 分钟，峰值显存约 11 GB。执行设置为关闭梯度检查点、每次编码 128 句，基准见 [`results/memory_benchmark.json`](results/memory_benchmark.json)。

CPU 自检（不需要模型和数据，有数据时会额外检查划分）：

```bash
cd relshift_qwen
PYTHONPATH=.:../relshift_bidirectional/src:../relshift_bidirectional/scripts python -m unittest discover -s tests
```

## 代码

| 文件 | 内容 |
|---|---|
| [`relshift_qwen/qwen_features.py`](relshift_qwen/qwen_features.py) | 冻结 Qwen 逐句似然统计 |
| [`relshift_qwen/lm_fusion.py`](relshift_qwen/lm_fusion.py) | LMFusion |
| [`relshift_qwen/train_model.py`](relshift_qwen/train_model.py) | 可见句训练、去重选轮、断点续跑、消融开关 |
| [`relshift_qwen/evaluate.py`](relshift_qwen/evaluate.py) | M4 标定、冻结后测试、报告 |
| [`relshift_qwen/split_data.py`](relshift_qwen/split_data.py) | 句级划分与重复句检测 |
| [`relshift_bidirectional/src/aigtd/relshift_model.py`](relshift_bidirectional/src/aigtd/relshift_model.py) | RelShift 主体、SupCon |
| [`relshift_bidirectional/src/aigtd/spectral.py`](relshift_bidirectional/src/aigtd/spectral.py) | 双向 DCT/Haar 频带 |
| [`relshift_bidirectional/src/aigtd/dp_decoder.py`](relshift_bidirectional/src/aigtd/dp_decoder.py) | M4 联合 DP 解码 |

报告中的运行使用的是加入消融开关之前的代码。`--ablation none` 与那份代码计算完全相同，只是配置里多记两个字段（`ablation`、`document_centering`）。
