# AdaFusion 扩刊实验版本档案

> 本档案记录扩刊主线的已发表基线、实验版本、代码差异和实验状态。以**实际代码与实验记录**为准；方案文档中的候选设计不自动视为已实现。新增版本只追加，不覆盖旧版本。

- **最后更新**：2026-12-12
- **当前代码提交**：`99a4de1` — `Add V5 and V6 directional TUM experiments`
- **研究主线**：方向性收益驱动的路由与跨模态修复
- **范围**：不记录 Mask/mask 实验分支。
- **设计参考**：[Plan A](AdaFusion_TIP_Plan_A.md)、[TIP Extension Plan](AdaFusion_TIP_Extension_Plan.md)

## 1. 记录约定

状态分为：已发表基线、已训练/已测试、训练中、历史版本、方案设想。每个版本记录唯一的 `experiment_version`、模型后缀、代码提交、相对前版差异、控制量和尺寸、损失、训练/测试状态、权重与指标路径。相近的模型名不代表相同代码；以 checkpoint 的 `args.experiment_version` 和代码提交为准。

扩刊版本沿用 `DualMoEEncoder + MoECrossFusionDecoder`。主干 MoE 为 4 专家、Top-1 路由；RUM/TUM 内部的“控制器专家”是生成 α/β 的小型专家，不是主干 MoE 专家。除非条目明确指出，版本变化不改 `RoutingFunction`、`SparseDispatcher` 或主干专家路由。

V1/V2 是历史版本，当前 `train.py` 不提供这两个训练开关；V3–V6 可用 CLI 选择。测试脚本从 checkpoint 的 `args.experiment_version` 设置模型结构后再加载权重。实验输出和大权重位于 `experiments/`，不要提交到 Git。

## 2. 版本总览

| 版本 | 名称/标识 | 主要改动 | 状态 |
|---|---|---|---|
| Published baseline | `DualMoEEncoder_MoECrossFusionDecoder_4_1` | 已发表的双 MoE 编码器和跨模态融合解码器 | 已发表，扩刊对照 |
| V1 | `RUM_TUM_FreqSoft` | 方向软系数；TUM 使用残差 FFT 幅度摘要 | 历史，已训练、测试 |
| V2 | `RUM_TUM_Grad8` | TUM 用 8 个水平/垂直结构统计替换 FFT 摘要 | 历史，已训练、测试 |
| V3 | `version3_loss` / `V3_RoutingConfidenceLoss` | TUM 增加样本级归一化门控熵项 | 已训练、已测试 |
| V4 | `version4_module` / `V4_SpatialActionMap` | TUM 从全局 β 扩展到 4×4 低分辨率空间 β 图 | 已训练、已测试；当前 CLI 默认 |
| V5 | `version5_route_prior` / `V5_MoERoutePrior` | 将 decoder MoE 稠密软路由先验送入 TUM | 训练中，GPU 1，screen `AdaFusion1` |
| V6 | `version6_spatial_moe` / `V6_FreqAwareSpatialMoE` | TUM 增加频率/梯度感知的局部软专家动作修正 | 训练中，GPU 2，screen `AdaFusion2` |

## 3. RUM/TUM 公共控制器（V1–V6 的基础）

### 3.1 RUM：频率条件的方向系数 α

RUM 输入有序的两路频率 embedding：目标频率、辅助频率、二者之差和逐元素乘积。IR→VI 与 VI→IR 使用独立方向分支。每个方向有 4 个控制器专家，以 softmax 门控做稠密加权；**不做 Top-k**。控制器预测四个非零动作分数，再拼入固定零动作，按 `[0,.25,.5,.75,1]` 的 softmax 期望输出连续 α。

```python
desc = torch.cat([freq_target, freq_aux,
                  freq_target - freq_aux, freq_target * freq_aux], dim=-1)
hidden = projection[direction](desc)
gate = softmax(controller_gate[direction](hidden))  # 4 个均参与
scores = sum(gate[:, e:e+1] * expert_e(hidden) for e in range(4))
scores = torch.cat([scores.new_zeros(batch, 1), scores], dim=-1)
alpha = (softmax(scores) * actions).sum(dim=-1, keepdim=True)
```

RUM 控制现有频率证据影响路由的强度。它不是收益标签预测器，α 也不是收益值。当前 V1–V6 没有进一步改变 RUM 结构。

### 3.2 TUM：跨模态残差方向系数 β

TUM 在跨注意力残差加回目标分支前，基于目标/辅助/残差全局摘要、相对能量、结构摘要及可用频率 embedding 预测 β。两方向分别计算。全局版返回 `[B,1]`，使用处 reshape 为 `[B,1,1,1]`；空间版返回 `[B,1,H,W]`。

```python
scores = soft_mixture_of_four_controller_experts(hidden)
scores = torch.cat([scores.new_zeros(batch, 1), scores], dim=-1)  # no-op 固定为 0
beta = (softmax(scores) * actions).sum(dim=-1, keepdim=True)
restored = target + beta * cross_modal_residual
```

固定动作集合是 `[0, 0.25, 0.5, 0.75, 1]`。β 是期望强度，非硬动作；两个方向不要求相等，也不要求和为 1。

### 3.3 辅助损失

TUM 复用批次级专家负载均衡项。`scripts/utils.py` 将模型返回的 MoE/TUM 辅助损失乘以 `0.01` 后加入融合任务损失。V3 另加样本级门控熵项；V4–V6 关闭这个熵项，保留负载均衡。主干 MoE 损失和路由仍按原实现运行。

## 4. 已发表基线

- **模型**：`DualMoEEncoder + MoECrossFusionDecoder`，主干 MoE 4 专家、Top-1。
- **实验对照名**：`DualMoEEncoder_MoECrossFusionDecoder_4_1`。
- V1 开始在这条主干上增加 RUM/TUM 系数控制；V1–V6 属于扩刊实验，不是原论文结果。
- 已发表表格见 `metirc/summary/main.tex`；汇总表见 `metirc/summary/IQA_Results_Summary.xlsx`。

## 5. V1 — FreqSoft

**模型名**：`DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_FreqSoft`
**状态**：历史版本；已训练并完成全量测试。
**权重**：`experiments/train/20261111-071120_DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_FreqSoft/weights/`
**测试/IQA**：`experiments/test/20261111-071120_DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_FreqSoft/`、`metirc/iqa/Ours/DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_FreqSoft/`。

这是首轮 RUM/TUM 软控制版本。TUM 用残差频谱幅度作为描述：空间池化后计算 FFT 幅度和 `log1p`，再池化成 4×4 频率摘要；RUM 使用两路 FrequencyEmbedding。四个控制器专家 soft-mixture，软动作集合在 V1–V6 中保持不变。专家最后一层偏置偏向最大动作，使初始化接近完整残差/频率路径。

```python
# FreqSoft 的历史频谱描述逻辑；V2 起被结构统计替代。
pooled = frequency_pool(residual).mean(dim=1, keepdim=True).float()
spectrum = torch.fft.fftshift(
    torch.fft.fft2(pooled, dim=(-2, -1)), dim=(-2, -1)
).abs()
frequency_summary = frequency_band_pool(torch.log1p(spectrum)).flatten(1)
```

主要局限是频谱被压成全局摘要，空间位置和方向结构信息有限。V2 针对 TUM 输入描述替换特征，保留 RUM 和软动作框架。

## 6. V2 — Grad8

**模型名**：`DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_Grad8`
**状态**：历史版本；已训练，best 权重已重测。
**权重**：`experiments/train/20261201-163434_DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_Grad8/weights/`
**分析**：[Grad8 测试分析记录](../metirc/summary/Grad8_Test_Analysis.md)。

V2 保留 V1 的 RUM、四专家软混合和动作期望，只把 TUM 的 4×4 FFT 摘要替换为 8 个方向结构统计量：水平、垂直两轴各有目标梯度均值、残差梯度均值、对数能量比、梯度对齐度。对应统计在当前 `TUM._structure_summary` 中：

```python
for axis in (-1, -2):
    target_edges = target.diff(dim=axis).float().abs().flatten(1)
    residual_edges = residual.diff(dim=axis).float().abs().flatten(1)
    target_mean = target_edges.mean(dim=1)
    residual_mean = residual_edges.mean(dim=1)
    log_ratio = (residual_mean + eps).log() - (target_mean + eps).log()
    alignment = (target_edges * residual_edges).sum(dim=1) / (
        target_edges.norm(dim=1) * residual_edges.norm(dim=1) + eps)
    stats.extend([target_mean, residual_mean, log_ratio, alignment])
```

FFT 摘要的 16 个值变为 8 个统计量，所以 TUM 投影层输入维度变化；V1 checkpoint 不可直接作为 V2 权重。V2 代码随 `6112476` 纳入仓库。

**已知结果摘要**：Grad8 的六项无参考 IQA 数据集宏均值均低于 FreqSoft；TUM 控制器专家门控熵接近 1、权重近似均匀。该现象促成 V3 假设，但不能单独证明梯度摘要无效或熵正则会提升融合质量。

| IQA | FreqSoft | Grad8 | 趋势（越大越好） |
|---|---:|---:|---|
| NIQE ↓ | 3.388 | 3.557 | Grad8 较差 |
| BRISQUE ↓ | 21.456 | 22.934 | Grad8 较差 |
| TRES ↑ | 61.918 | 60.411 | Grad8 较差 |
| MUSIQ ↑ | 51.323 | 50.896 | Grad8 较差 |
| CLIPIQA+ ↑ | 0.3964 | 0.3929 | Grad8 较差 |
| PIQE ↓ | 34.910 | 36.354 | Grad8 较差 |

以上来自 19 个数据集等权宏均值及配对测试记录，不是因果结论。详细限定见分析文档。

## 7. V3 — Routing Confidence Loss

**CLI**：`--experiment_version version3_loss`；**后缀**：`V3_RoutingConfidenceLoss`
**状态**：已训练、已用 best 权重重新测试。
**目录**：`experiments/train/20261208-015448_DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_V3_RoutingConfidenceLoss/`
**实现提交**：`6aa1e1a` 加入熵项；`90640af` 加入 V3/V4 版本开关。

V3 的目标是减少 V2 观察到的单样本门控均匀现象。保留 batch 级负载均衡，同时加归一化的逐样本门控熵，鼓励每个样本对控制器专家形成更明确的软偏好；batch 均衡降低所有样本塌到单一专家的风险。

```python
importance = gate_weights.float().sum(dim=0)
balance = (importance.std() / (importance.mean() + 1e-8)) ** 2
entropy = -(gate_weights * gate_weights.clamp_min(1e-8).log()).sum(dim=-1).mean()
entropy = entropy / math.log(max(num_control_experts, 2))
routing_loss = balance + entropy  # V3 权重为 1
```

V3 不增加参数、教师、收益标签或专家前向，不改变 TUM 的全局 β 输出；总辅助损失沿用 `0.01` 系数。熵降低只是路由行为变化，不等同于图像质量提升，需与 V2 和发表基线一起比较。

## 8. V4 — Spatial Action Map

**CLI**：`--experiment_version version4_module`；**后缀**：`V4_SpatialActionMap`
**状态**：已训练、已用 best 权重重新测试；当前 CLI 默认值。
**目录**：`experiments/train/20261208-095915_DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_V4_SpatialActionMap/`
**实现提交**：`90640af`。

V4 增加零初始化 `Conv2d(2*dim, 5, 1)`，输入为目标和残差拼接后池化到 4×4 的特征。局部动作分数与 TUM 全局动作分数相加；每个网格位置独立对 `[0,.25,.5,.75,1]` 求软期望，形成 `[B,1,4,4]`，再插值到残差分辨率。

```python
local = spatial_pool(torch.cat([target, residual], dim=1))  # [B,2C,4,4]
local_scores = spatial_action_head(local)                   # [B,5,4,4]
weights = softmax(global_scores[:, :, None, None] + local_scores, dim=1)
beta_grid = (weights * actions.view(1, 5, 1, 1)).sum(dim=1, keepdim=True)
beta = F.interpolate(beta_grid, size=residual.shape[-2:], mode="bilinear",
                     align_corners=False)
```

新增参数约为每个 TUM `10*dim + 5`。零初始化让初始位置分布一致，之后可学习空间变化。V4 关闭 V3 样本熵项、保留 batch 均衡。它只控制同一个残差在何处注入，不选择多个候选残差，也没有局部收益标签。

## 9. V5 — MoE Route Prior

**CLI**：`--experiment_version version5_route_prior`；**后缀**：`V5_MoERoutePrior`
**状态**：训练中；screen `AdaFusion1`、物理 GPU 1。
**目录**：`experiments/train/20261212-100412_DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_V5_MoERoutePrior/`
**日志**：`experiments/train/20261212_V5_MoERoutePrior_train.log`；**代码提交**：`99a4de1`。

V5 保留 V4 的空间动作图，并把当前 decoder MoE 的路由偏好作为 TUM 额外条件。`MoECrossAttention` 使用已有空间 gate logits 与频率 gate logits 形成干净的稠密 softmax 摘要 `[B,4]`，在 `no_grad` 下计算：

```python
with torch.no_grad():
    route_logits = routing.gate(x)
    if freq_emb is not None:
        route_logits = route_logits + routing.freq_gate(freq_emb)
    route_prior = torch.softmax(route_logits.float(), dim=-1)  # [B,4]
```

TUM 再用每方向独立的零初始化 `Linear(4, hidden_dim, bias=False)` 加到控制器 hidden。路由摘要是条件特征，不是收益分数；基础 `RoutingFunction` 的实际 noisy Top-k 路由和专家执行没有改动。两个方向共增加 `2*4*64=512` 个参数/每个 TUM；没有新增高分辨率特征图。

```python
hidden = descriptor_projection(descriptor)
hidden = hidden + route_prior_projection[direction](route_prior)
```

V5 用于检验“生成候选残差的专家组合”能否帮助 TUM 判断该方向应注入多少。训练完成后应与 V4 同测试设置比较，并按方向和尺度分析 β 与路由分布。

## 10. V6 — Frequency-Aware Spatial MoE

**CLI**：`--experiment_version version6_spatial_moe`；**后缀**：`V6_FreqAwareSpatialMoE`
**状态**：训练中；screen `AdaFusion2`、物理 GPU 2。
**目录**：`experiments/train/20261212-100412_DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_V6_FreqAwareSpatialMoE/`
**日志**：`experiments/train/20261212_V6_FreqAwareSpatialMoE_train.log`；**代码提交**：`99a4de1`。

V6 让 TUM 在 4×4 网格上对动作分数作局部修正。输入包括目标、辅助、残差各自池化特征（`3*dim` 通道）；三者的水平和垂直绝对梯度均值（6 通道）；以及目标、辅助频率 embedding 广播到 4×4 的特征（`2*freq_dim` 通道）。因此 `local_dim = 3*dim + 6 + 2*freq_dim`。

```python
local_hidden = projection[direction](local_descriptor)        # [B,64,4,4]
gate = softmax(gate_conv[direction](local_hidden), dim=1)      # [B,4,4,4]
deltas = stack([expert(local_hidden) for expert in experts], dim=1)
local_delta = (deltas * gate.unsqueeze(2)).sum(dim=1)          # [B,4,4,4]
local_delta = cat([zeros_noop_delta, local_delta], dim=1)      # [B,5,4,4]
weights = softmax(global_scores[:, :, None, None] + local_delta, dim=1)
beta_grid = (weights * actions.view(1, 5, 1, 1)).sum(dim=1, keepdim=True)
beta = interpolate(beta_grid, size=residual.shape[-2:])
```

每方向用一个 `1×1 Conv(local_dim→64)` 编码局部输入，一个门控卷积产生 4 专家概率；四个小专家各用 `1×1 Conv(64→4)` 生成非零动作修正，全部参与软加权，不做 Top-k，也不复用主干专家权重。专家输出末层零初始化，因此训练初始时局部修正为零，动作分布是全局 TUM 预测的空间广播。V6 的“频率感知”来自全局频率向量和局部梯度/特征统计，不是在每个网格位置单独执行 FFT。

每个 TUM 的新增参数约为 `128*local_dim + 2728`（两方向合计）；专家只处理 4×4 图，显存开销低于全分辨率专家特征，但仍会计算四个小控制器专家，不能视为稀疏计算加速。V6 关闭 V3 熵项，保留 batch 均衡。

V6 与 V4 的差异：V4 用一个卷积头生成局部动作分数；V6 用局部门控加四个专家生成动作分数修正。V6 不使用 V5 的 decoder route prior。

## 11. 当前运行和结果来源

| 版本 | Screen/GPU | 当前日志 | 完成后需要补录 |
|---|---|---|---|
| V5 | `AdaFusion1` / GPU 1 | `experiments/train/20261212_V5_MoERoutePrior_train.log` | 实际完成 epoch、中断情况、best epoch、测试权重和指标结论 |
| V6 | `AdaFusion2` / GPU 2 | `experiments/train/20261212_V6_FreqAwareSpatialMoE_train.log` | 同上，并与 V4/V5 比较 |

同秒启动令 V5/V6 输出目录时间戳相同，完整模型后缀区分二者。完成后使用 best checkpoint 测试，数据集和参数沿用既定测试配置。IQA 单图结果在 `metirc/iqa/Ours/<实验名>/`，汇总写入 `metirc/summary/IQA_Results_Summary.xlsx`。本档案记录结论和链接，不复制整张指标表，以总表作为指标单一来源。

## 12. 与 Plan A A1 的实现边界

Plan A A1 的完整方案要求相对 no-op 参照定义条件收益，并用固定教师/探针的配对干预风险差监督收益头。V1–V6 目前实现的是方向软系数、TUM 控制器 MoE、空间动作调制以及路由/频率条件；**尚未实现 A1 的显式收益预测与收益标签监督**：

1. RUM 根据双路频率 embedding 生成 α，没有输出 `[0,.5,1]` 的逐动作收益，也没有收益干预标签。
2. TUM 根据目标、辅助、残差等摘要预测 β；依赖既有融合损失与 MoE 辅助损失，没有教师收益标签，也未显式回归 `risk(no-op)-risk(action)`。
3. V3 熵项是控制器专家使用正则，不是收益监督；V4–V6 改变 TUM 的空间粒度或条件输入。
4. 当前论文表述应与代码一致，描述为软方向系数控制、decoder 路由条件化或空间软专家动作调制。未添加对应监督前，不应称为“已实现收益估计器/收益监督”。

## 13. 新版本追加模板

新版本确定后，复制模板并在“版本总览”增加一行；实现、checkpoint、模型名和文档中的唯一版本标识保持一致。先记录方案和提交，再记录训练；训练未结束前不填写最终指标结论。

```markdown
## V7 — <短名称>

**CLI**：`--experiment_version <唯一值>`；**模型后缀**：`V7_<Suffix>`
**前版对照**：<版本>；**状态**：方案/已实现/已训练/已测试
**代码提交**：`<commit>`；**输出目录/日志/权重**：`<路径>`

### 模块设计
- 要解决的观察问题：
- 输入、输出、张量尺寸：
- 相对前版改变的部分：
- 公式或核心代码：
- 损失、是否改变主干 MoE：
- 参数量、显存/计算影响：
- 旧 checkpoint 兼容条件：

### 实验与结果
- 训练命令、GPU、开始/结束、best epoch、中断情况：
- 测试权重、数据集和测试设置：
- 指标文件：
- 相对最近版本及已发表基线的变化：
- 结论与下一步：
```

## 14. 代码索引

| 内容 | 文件/位置 |
|---|---|
| RUM 频率描述与方向软系数 α | `model/MoEBlock.py`，`class RUM` |
| TUM 描述、损失、V3–V6 分支 | `model/MoEBlock.py`，`class TUM` |
| V5 decoder 路由先验 | `model/MoEBlock.py`，`MoECrossAttention.forward` |
| 双向残差和 β 调用 | `model/MoEBlock.py`，`MoECrossFusionModule.forward` |
| 给所有 TUM 设置实验版本 | `model/AdaFusion.py`，`set_experiment_version` |
| CLI、默认值、实验目录名 | `train.py`，`__main__` / `main` |
| checkpoint 版本恢复与模型加载 | `test.py`，checkpoint 加载处 |
| 辅助损失权重 | `scripts/utils.py`，`train_one_epoch` |
