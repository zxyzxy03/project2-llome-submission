# Inner-loop 生成分布 ES 接入实验

## 1. 范围与目标定义

这是对 **inner-loop 候选生成分布** 的小型接入实验，只使用一个 f2 实例
(`random_seed=50494`)、一个已训练的 Pythia-410M LoRA adapter，以及初始 seed
加三个固定配置的重复搜索 seed。
定位是 **单实例、少量搜索 seed 的 LLM 生成分布 ES 接入诊断**；重复 seed 仍属于同一实例，
不是多个任务实例。它不是完整 LLOME 复现，也不训练 MargE 或 outer loop，
也不宣称发现新最优解或稳定优越性。

固定起点集 `S` 上，原始目标定义为：

```text
J(θ) = E_{x∈S} [ R(G_θ(x)) ]
```

Gaussian-smoothed 目标定义为：

```text
J_σ(θ) = E_{x∈S, z~N(0,I)} [
            ( R(G_{θ+σ⊙z}(x)) + R(G_{θ-σ⊙z}(x)) ) / 2
         ]
```

`G_θ(x)` 是从起点 `x` 出发的一次 greedy 生成；`R` 是真实 f2 oracle 奖励
(`R=-objective`，不可行或解析失败为 `-0.1`)。ES 的 mean gradient 估计的是
`∇_θ J_σ`，不是原始 `J` 的梯度。独立 probe 测量的是 `J(θ_initial)` 与
`J(θ_final)`。

## 2. 代码接入点

共享仓库的 inner-loop 入口（只读参考）：

```text
project2_6617_extracted/Project2-6617-changes-acceleration/llome-replication/iterative_generation.py
  run_iterative_generation()           line 56
  prompt formatting                    line 137
  model_client.generate_texts_batched  line 143
  truncate first "]"-closed output      lines 149-158
  parse_particle_and_score             line 173
  next input selection                 lines 200-217
```

本实验复用 `our_codes` 中已有的最小接口，而不复制大型 `finetune_utils`：

- `es_only.policy.prompt`：与 `formatting_texts_func_edit_pairs(include_target=False)` 的单粒子序列化一致；
- `es_only.policy.ParameterSpace`：只搜索输出头任务 token 行和 final LayerNorm；
- `es_only.policy.Generator`：共享 prompt、严格解析、greedy 生成和 `]` 停止规则；
- `es_only.core.Oracle`：缓存、真实调用、无效输出和 event journal；
- `inner_loop_es.estimators`：三种 arm 的更新公式。

新增代码全部位于 `our_codes/inner_loop_es/`，`llome-replication/` 未修改。

## 3. 搜索变量与模型

- Base model：`EleutherAI/pythia-410m`，revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`。
- Adapter：`final_confirmation/minimal_410m_sft/training/adapter`，保持激活且冻结。
- 搜索变量 `θ`：`ParameterSpace(..., last_blocks=0)`，共 **76800** 个标量：
  - 73 个输出头 token 行 × 1024 = 74752；
  - final LayerNorm weight + bias = 2048。
- Adapter 的 48 个 LoRA tensor / 786432 个标量全部 `requires_grad=False`；
  base model 的非 LoRA 参数也全部冻结。
- 生成设置：greedy，`num_beams=1`，`num_return_sequences=1`，
  `max_new_tokens=128`，batch 8，遇到第一个 `]` 停止。

## 4. 估计器

记方向 `z_i ~ N(0,I)`，每个起点 `x_b` 的奖励为 `r⁺_{b,i}`、`r⁻_{b,i}`，
并对起点取平均：

```text
r̄⁺_i = mean_b r⁺_{b,i}
r̄⁻_i = mean_b r⁻_{b,i}
q_i   = (r̄⁺_i + r̄⁻_i) / 2
```

### no_update

仍然生成并评分同一批扰动候选，但：

```text
θ ← θ
σ ← σ
```

这是“扰动但不保留更新”的对照。

### fixed Gaussian ES

```text
g_μ = (1/D) Σ_i (r̄⁺_i - r̄⁻_i) z_i / (2σ)
θ ← θ + α_μ g_μ
σ = 0.01
```

### adaptive diagonal ES

Mean 梯度同上，`σ` 为逐坐标向量。log-sigma 使用 leave-one-direction-out baseline：

```text
b_minus_i = (Σ_{j≠i} q_j) / (D - 1)

g_logσ = (1/D) Σ_i (q_i - b_minus_i) * (z_i ⊙ z_i - 1)

logσ ← clip(logσ + α_σ g_logσ, log σ_min, log σ_max)
σ ← exp(logσ)
```

此公式是本轮要求的新估计器；此前 action-space f2 实验的文件和历史结果均未修改。

固定超参数：`σ₀=0.01`，`σ_min=0.005`，`σ_max=0.02`，
`α_μ=1e-4`，`α_σ=1e-3`，`D=4`，`B=8`，20 steps。

## 5. 起点选择与邻域隔离

264 个最终历史中的 3066 个唯一 feasible 序列参与筛选，最终选出：

```text
8 个 search starts
8 个 probe starts（不参与更新）
```

规则在运行前固定：

- 每个起点与 491 个训练对的 source/target 的最小 Hamming 距离 ≥ 4；
- 16 个起点两两最小 Hamming 距离 ≥ 4；
- 按 objective 排名分 16 层，交替分配 search/probe；
- 没有任何层缺候选，也没有从层外补选；
- 最终记录：`min_training_distance=4`，`min_pairwise_distance=21`。

search/probe 的序列、objective、来源和距离保存在
`final_confirmation/inner_loop_es/starts.json`。没有为了凑数而放宽规则。

## 6. 预算与生成次数

每个 arm：

```text
搜索：20 steps × 8 prompts × 4 directions × 2 signs = 1280 次生成
probe：8 starts × 2 个快照（initial/final）       =   16 次生成
合计：                                             1296 次生成
```

三个 arm：

```text
候选尝试：3 × 1296 = 3888
Oracle 新调用上限：3 × 1296 = 3888
Generator 调用：3 × (160 + 2) = 486 次
```

没有额外生成“搜索起点的未扰动候选”。`probe` 的 8 个起点只用于 initial/final
probe，不参与 ES 更新。

## 7. 必要检查

| 检查 | 结果 |
|---|---|
| 小维度二次函数 mean-gradient 与解析值 | 通过（Monte Carlo，公式见 `estimators.py`） |
| 小维度二次函数 log-sigma 梯度与 `-2σ²` | 通过（leave-one-direction-out baseline） |
| 写入 θ 后同一生成模型 logits 改变 | 通过，最大 logit 变化 6.2404 |
| 写回原 θ 后参数完全恢复 | 通过，`readback_exact=true` |
| 写回后 logits 完全恢复 | 通过，最大差 0.0 |
| Adapter 激活 | 通过，logit 最大差 9.8571 |
| Adapter 冻结 | 通过，48 个 tensor / 786432 个标量全部冻结 |
| Base model 非 LoRA 参数冻结 | 通过 |
| 三个 arm 的 initial probe 一致 | 通过，序列和奖励均相同 |
| no_update 结束时中心参数未变 | 通过 |
| checkpoint resume 不重复计费 | 通过，`oracle.jsonl` SHA256 前后相同 |

单元测试日志：`unit_tests.log`；resume 记录：
`checks/resume_no_double_billing.json`。

## 8. Pilot（单独记录，不混入正式实验）

正式实验前运行了 2-step pilot，沿用正式超参数，只缩短步数：

| arm | 搜索生成 | probe 生成 | 新 oracle 调用 | cache hits | invalid | runtime | peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| no_update | 128 | 16 | 17 | 111 | 0 | 28.47 s | 2114.1 MiB |
| fixed | 128 | 16 | 17 | 111 | 0 | 28.92 s | 2114.4 MiB |
| adaptive | 128 | 16 | 17 | 111 | 0 | 29.10 s | 2115.0 MiB |

三 arm 的 initial probe 一致，no_update 参数未变。Pilot 结果在
`final_confirmation/inner_loop_es/pilot/`，没有计入正式实验。

第一次 pilot 使用的起点按 objective 排序取前 16 个，probe 全部是 optimal，
无法区分差异；该次结果保存在 `pilot_degenerate_starts/`，未用于结论。之后
修正为按 objective 分层选择，规则没有放宽。其他修复前的 pilot 也保留在
`pilot_pre_base_freeze_fix/` 和 `pilot_pre_freeze_label_fix/`，正式结论只使用
当前 `pilot/` 和 `formal/`。

## 9. 正式结果（20 steps × 3 arms）

| arm | probe initial J | probe final J | probe ΔJ | overall max reward (supplementary) | 搜索 new | 搜索 cache | 搜索 invalid | runtime | peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no_update | 0.368652 | 0.368652 | 0.0 | 1.0 | 91 | 1184 | 5 | 245.36 s | 2276.1 MiB |
| fixed | 0.368652 | 0.368652 | 0.0 | 1.0 | 90 | 1185 | 5 | 243.84 s | 2114.4 MiB |
| adaptive | 0.368652 | 0.368652 | 0.0 | 1.0 | 90 | 1185 | 5 | 248.05 s | 2115.0 MiB |

三个 arm 的 initial probe 序列和奖励完全相同。`no_update` 的中心参数在结束时
与初始值完全一致。

### Oracle 统计

正式实验的 3888 个候选尝试中：

| arm | 新调用（可行） | 新调用（不可行） | 搜索 cache | probe cache | 总 cache | 解析失败 | 新调用合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| no_update | 65 | 26 | 1184 | 16 | 1200 | 5 | 91 |
| fixed | 64 | 26 | 1185 | 16 | 1201 | 5 | 90 |
| adaptive | 64 | 26 | 1185 | 16 | 1201 | 5 | 90 |
| 合计 | 193 | 78 | 3554 | 48 | **3602** | 15 | **271** |

新解析成功但不可行的序列也计为真实调用；cache hit 和解析失败分开记录。
3888 次尝试 = 271 次新调用 + 3602 次 cache hit + 15 次解析失败。
`probe` 的 48 次尝试全部是 cache hit，没有新调用。

### 参数更新与候选统计分开

- 参数更新效果：三个 arm 的独立 probe `ΔJ` 都是 **0.0**。
- 搜索起点 0 的起始 fitness 已经是 **1.0**（objective `-1.0`，即 optimal）。
  step 1 的第一个 reward=1 候选就是该起点的复制输入。因此本轮没有“发现新最优解”；
  整体最大 reward=1.0 只能作为补充统计。
- 逐起点 best gain：只有 start 6 为 **0.09375**（0.1875 → 0.28125）；
  其余 7 个起点为 **0**。三个 arm 的 best gain 相同。
- `best - mean` 只作为逐步描述统计：no_update 平均 0.5576，fixed/adaptive 平均
  0.5571。它不被称为因果“筛选收益”，也没有累加成总收益。
- fixed/adaptive 各有 **10/1280** 个对应搜索候选不同于 no_update；
  fixed 与 adaptive 的对应搜索候选 **完全相同**（0/1280 差异）。
- 三个 arm 的独立 probe 初末输出均未变化，且 **8/8 全部复制输入**。
- fixed/adaptive 的 `update_l2` 累计约 0.4679，参数确实写入了；但参数更新没有
  改变 probe 输出。
- adaptive 的 `σ` 均值从 0.009999998 变到 0.009999997，范围为
  0.0099939–0.0100043，未触发上下界裁剪；log-sigma 梯度范数平均约 4.31。
  `σ` 参数发生了更新，但这并不等于学到了有效策略。

### 逐起点比较表（主表指标为 best gain）

完整机器可读版本：`per_start_table.csv`；同内容 Markdown：`per_start_table.md`。

| arm | start | start fitness | best generated | best gain | strict improvements | copies | candidates | copy rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no_update | 0 | 1 | 1 | 0 | 0 | 140 | 160 | 0.8750 |
| no_update | 1 | 0.75 | 0.75 | 0 | 0 | 154 | 160 | 0.9625 |
| no_update | 2 | 0.5625 | 0.5625 | 0 | 0 | 141 | 160 | 0.8812 |
| no_update | 3 | 0.421875 | 0.421875 | 0 | 0 | 140 | 160 | 0.8750 |
| no_update | 4 | 0.375 | 0.375 | 0 | 0 | 147 | 160 | 0.9187 |
| no_update | 5 | 0.28125 | 0.28125 | 0 | 0 | 142 | 160 | 0.8875 |
| no_update | 6 | 0.1875 | 0.28125 | 0.09375 | 1 | 114 | 160 | 0.7125 |
| no_update | 7 | 0.09375 | 0.09375 | 0 | 0 | 146 | 160 | 0.9125 |
| fixed_gaussian_es | 0 | 1 | 1 | 0 | 0 | 142 | 160 | 0.8875 |
| fixed_gaussian_es | 1 | 0.75 | 0.75 | 0 | 0 | 155 | 160 | 0.9688 |
| fixed_gaussian_es | 2 | 0.5625 | 0.5625 | 0 | 0 | 143 | 160 | 0.8938 |
| fixed_gaussian_es | 3 | 0.421875 | 0.421875 | 0 | 0 | 140 | 160 | 0.8750 |
| fixed_gaussian_es | 4 | 0.375 | 0.375 | 0 | 0 | 147 | 160 | 0.9187 |
| fixed_gaussian_es | 5 | 0.28125 | 0.28125 | 0 | 0 | 142 | 160 | 0.8875 |
| fixed_gaussian_es | 6 | 0.1875 | 0.28125 | 0.09375 | 1 | 115 | 160 | 0.7188 |
| fixed_gaussian_es | 7 | 0.09375 | 0.09375 | 0 | 0 | 145 | 160 | 0.9062 |
| adaptive_diagonal_es | 0 | 1 | 1 | 0 | 0 | 142 | 160 | 0.8875 |
| adaptive_diagonal_es | 1 | 0.75 | 0.75 | 0 | 0 | 155 | 160 | 0.9688 |
| adaptive_diagonal_es | 2 | 0.5625 | 0.5625 | 0 | 0 | 143 | 160 | 0.8938 |
| adaptive_diagonal_es | 3 | 0.421875 | 0.421875 | 0 | 0 | 140 | 160 | 0.8750 |
| adaptive_diagonal_es | 4 | 0.375 | 0.375 | 0 | 0 | 147 | 160 | 0.9187 |
| adaptive_diagonal_es | 5 | 0.28125 | 0.28125 | 0 | 0 | 142 | 160 | 0.8875 |
| adaptive_diagonal_es | 6 | 0.1875 | 0.28125 | 0.09375 | 1 | 115 | 160 | 0.7188 |
| adaptive_diagonal_es | 7 | 0.09375 | 0.09375 | 0 | 0 | 145 | 160 | 0.9062 |

整体最大 reward=1.0 仅作补充：它来自 start 0 的复制输入，不是新发现的 improvement。
每起点 160 个候选 = 20 steps × 4 directions × 2 signs。

### 重复搜索 seed（20261214、20261215、20261216）

同一 f2 实例、同一 adapter、同一组 8+8 starts；每个 seed 重新运行三 arm，各 20 步。
9 个 run 全部完成并通过 `run_manifest.json` 校验；没有 resume 或跳过已有 run。

| arm | 平均 avg best gain | probe 奖励变化均值 | probe 初末输出变化数 | 平均复制率 | 平均解析率 | 平均可行率 | 新调用 | cache hits | 解析失败 | 累计时间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no_update | 0.0 | 0.0 | 0 | 0.8857 | 0.9927 | 0.9635 | 271 | 3589 | 28 | 833.3 s |
| fixed | 0.0 | 0.0 | 0 | 0.8906 | 0.9930 | 0.9643 | 264 | 3597 | 27 | 796.8 s |
| adaptive | 0.0 | 0.0 | 0 | 0.8906 | 0.9930 | 0.9643 | 264 | 3597 | 27 | 821.2 s |

- 三个新 seed 共 **11664** 次候选尝试：**799** 次新调用、
  **10783** 次 cache hit、**82** 次解析失败。
- 每个 run 的 probe 初末输出都是 **8/8 复制输入**；变化数为 0，奖励变化为 0。
- 每起点 best gain 在三个新 seed 中全部为 0；相对同一 seed 的 no_update，
  fixed/adaptive 的 48 个逐起点 best-gain 成对差也全部为 0。
- 复制率有少量差异，但没有转化为 best gain 差异。
- start 0 仍是已 optimal 的起点；复制它不算搜索成功。
- 这只是同一实例上的 3 个搜索 seed，不是 3 个任务实例。

明细：`repeats/analysis/` 下的 `per_start_metrics.csv`、`run_metrics.csv`、
`pairwise_vs_no_update.csv`、`probe_metrics.csv`、`arm_seed_summary.csv`。

## 10. 解释

本轮没有得到参数更新带来收益的证据：

- 三个 arm 的 probe 参数更新差都是 0；probe 初末输出都没有变化，且全部复制输入；
- 三个 arm 的搜索平均奖励轨迹几乎相同；fixed/adaptive 与 no_update 只有
  10/1280 个对应候选不同，fixed 与 adaptive 之间没有候选差异；
- 整体最大 reward 在 no_update 中已为 1.0，来源是已经 optimal 的 start 0 的
  复制输入，不是 ES 更新收益；
- adaptive 的 σ 只发生了很小变化，没有观察到 probe 输出或每起点 best gain
  的改善。

这是零收益/负结果，不是方法优越性的证明。保留结果，没有根据结果调参或重跑正式实验。

## 11. 限制

- 单 f2 实例、单 adapter、单组固定超参数；三个新 seed 只是同一实例上的搜索 seed，不是多个任务实例。
- 没有做多实例验证；不能据此作跨实例泛化结论。
- 8 个 search starts 和 8 个 probe starts 是固定集合，不是独立任务样本。
- `J` 的 probe 只有 8 个起点，差异为 0 不代表在所有序列上完全无差异。
- 只优化 inner-loop 生成分布；没有完成完整 LLOME，也没有 MargE/outer-loop 结果。
- 不包含其他同学的实验结果。
- 结论只在“候选分布优化”的范围内陈述，不作稳定优越性或完整复现声明。

## 12. 复现命令

从 `our_codes/` 运行：

```powershell
# 选起点（只在已评分历史上操作）
python inner_loop_es/select_starts.py `
  --history ..\..\..\..\f2_final_history.csv `
  --training-pairs ..\..\..\..\final_confirmation\minimal_410m_sft\train_pairs.jsonl `
  --output ..\..\..\..\final_confirmation\inner_loop_es\starts.json

# 单元检查
python -m unittest inner_loop_es.test_estimators inner_loop_es.test_shared_adapter -v

# 单 arm（正式）
python -m inner_loop_es.run_inner_loop_es `
  --config inner_loop_es/configs/inner_loop_es_f2.json `
  --arm no_update `
  --out final_confirmation/inner_loop_es/formal/no_update

# 汇总
python inner_loop_es/compare_arms.py `
  --root final_confirmation/inner_loop_es/formal `
  --output-prefix final_confirmation/inner_loop_es/formal/comparison
```
