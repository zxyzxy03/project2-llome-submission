# Ehrlich f2：最终确认（seeds 100–109）

## 0. 范围与实例说明

- f2 实例固定为 `random_seed=50494`；最终 seeds 100–109 是**同一实例上的搜索重复**，不是 10 个任务实例。
- 三方法在每个 seed 上共享同一初始化；实际上 `Ehrlich.initial_solution` 会把生成器重置到 50494，因此 30 个 run 的初始化序列也完全相同。
- 每方法每 seed 严格 5000 次真实 f2 评分，含初始化和重复候选；30 个 run 合计 150000 次。
- 最优 objective 为 `-1.0`；`regret = best_objective + 1.0`，最优时 regret 为 0。
- 最终运行使用已冻结配置和代码哈希；未根据最终结果调参。

## 1. 冻结配置与完整性

- 冻结配置：`f2_final_config.json`（config SHA256 `43cf28e9506958f226fc9df1d708d5c8b7bb3f271ffada27b8fbc0eea7db3040`）。
- f2 配置：`{"num_states": 32, "dim": 32, "num_motifs": 4, "motif_length": 4, "quantization": 4, "noise_std": 0.0, "negate": true, "random_seed": 50494}`。
- 预算：每 run `5000`，30 runs，计划 `150000` 次真实评分。
- 主梯度检查：`f2_adaptive_es_gradient_checks_lowdim.json`，状态 `passed`。
- 代码哈希：

| file | sha256 |
|---|---|
| f2_plateau_search.py | 64aca84e36835cf9941fe0ff63e7ab2a2883cf152194e4fae0572e5c45efd839 |
| f2_adaptive_es.py | 0f2cfc76a8c0804da9b239b7047ed36fcfda045dcceba2f743f434a14c5d5cef |
| f2_adaptive_es_search.py | df494dc688a5e576d65ecc743de4302edc9b4715f036bc3b78a5287944f198f1 |
| f2_final_confirm.py | b22f9b0557693578dbec8b2ef6742ab7373567c6a07b915a2d9fcfcb2ddcd612 |

- 机械校验：`all_passed=True`；每 seed 三方法共享初始化：`True`；不同初始化序列数：`1`。
- 本轮新调用：`150000`；调用账本 invocations：`1`。

## 2. 最终确认：每 seed 结果

每行对应一个 run；`optimal` 表示 best objective 是否达到 -1.0。

| seed | method | best objective | regret | optimal | feasible | duplicate | elapsed s |
|---|---|---|---|---|---|---|---|
| 100 | random | -0.421875 | 0.578125 | no | 0.6166 | 0.0046 | 6.68 |
| 100 | fixed Gaussian ES | -0.750000 | 0.250000 | no | 0.6444 | 0.0076 | 8.15 |
| 100 | adaptive diagonal ES | -0.562500 | 0.437500 | no | 0.6760 | 0.0090 | 8.00 |
| 101 | random | -0.562500 | 0.437500 | no | 0.6270 | 0.0048 | 6.62 |
| 101 | fixed Gaussian ES | -0.750000 | 0.250000 | no | 0.6322 | 0.0054 | 7.95 |
| 101 | adaptive diagonal ES | -0.750000 | 0.250000 | no | 0.6652 | 0.0090 | 7.93 |
| 102 | random | -0.750000 | 0.250000 | no | 0.6266 | 0.0040 | 6.49 |
| 102 | fixed Gaussian ES | -0.421875 | 0.578125 | no | 0.6422 | 0.0068 | 7.98 |
| 102 | adaptive diagonal ES | -1.000000 | 0.000000 | yes | 0.6668 | 0.0076 | 8.01 |
| 103 | random | -0.562500 | 0.437500 | no | 0.6238 | 0.0062 | 6.28 |
| 103 | fixed Gaussian ES | -0.750000 | 0.250000 | no | 0.6390 | 0.0064 | 7.84 |
| 103 | adaptive diagonal ES | -0.750000 | 0.250000 | no | 0.6556 | 0.0100 | 7.77 |
| 104 | random | -1.000000 | 0.000000 | yes | 0.6076 | 0.0048 | 6.35 |
| 104 | fixed Gaussian ES | -0.750000 | 0.250000 | no | 0.6602 | 0.0054 | 8.63 |
| 104 | adaptive diagonal ES | -0.750000 | 0.250000 | no | 0.6860 | 0.0094 | 8.67 |
| 105 | random | -1.000000 | 0.000000 | yes | 0.6116 | 0.0040 | 6.92 |
| 105 | fixed Gaussian ES | -0.421875 | 0.578125 | no | 0.6364 | 0.0074 | 8.27 |
| 105 | adaptive diagonal ES | -0.375000 | 0.625000 | no | 0.6606 | 0.0082 | 7.86 |
| 106 | random | -1.000000 | 0.000000 | yes | 0.6264 | 0.0046 | 6.46 |
| 106 | fixed Gaussian ES | -0.316406 | 0.683594 | no | 0.6374 | 0.0052 | 7.77 |
| 106 | adaptive diagonal ES | -0.562500 | 0.437500 | no | 0.6520 | 0.0088 | 7.95 |
| 107 | random | -0.750000 | 0.250000 | no | 0.6228 | 0.0044 | 6.44 |
| 107 | fixed Gaussian ES | -0.500000 | 0.500000 | no | 0.6294 | 0.0074 | 7.92 |
| 107 | adaptive diagonal ES | -0.750000 | 0.250000 | no | 0.6520 | 0.0098 | 8.06 |
| 108 | random | -0.750000 | 0.250000 | no | 0.6298 | 0.0056 | 6.45 |
| 108 | fixed Gaussian ES | -0.421875 | 0.578125 | no | 0.6408 | 0.0072 | 8.01 |
| 108 | adaptive diagonal ES | -1.000000 | 0.000000 | yes | 0.6886 | 0.0092 | 8.03 |
| 109 | random | -0.562500 | 0.437500 | no | 0.6232 | 0.0040 | 6.50 |
| 109 | fixed Gaussian ES | -0.375000 | 0.625000 | no | 0.6304 | 0.0048 | 8.05 |
| 109 | adaptive diagonal ES | -0.750000 | 0.250000 | no | 0.6828 | 0.0120 | 7.99 |

## 3. 最终确认：汇总（10 个搜索重复）

| method | n | mean best | std best | median best | best success | mean regret | std regret | median regret | mean feasible | mean duplicate | mean elapsed s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 10 | -0.735938 | 0.210464 | -0.750000 | 3 | 0.264062 | 0.210464 | 0.250000 | 0.6215 | 0.0047 | 6.52 |
| fixed Gaussian ES | 10 | -0.545703 | 0.181584 | -0.460938 | 0 | 0.454297 | 0.181584 | 0.539062 | 0.6392 | 0.0064 | 8.06 |
| adaptive diagonal ES | 10 | -0.725000 | 0.191395 | -0.750000 | 2 | 0.275000 | 0.191395 | 0.250000 | 0.6686 | 0.0093 | 8.03 |

`best success` = 在该方法的 10 个搜索重复中，best objective 达到 -1.0 的次数。

### 3.1 自适应分布：最终 10 个搜索重复

`sigma` 是逐坐标步长；初始均为 1，裁剪区间为 `[0.5, 2.0]`。本表来自 `f2_final_sigma_summary.csv`，不新增评分调用。

| seed | sigma initial mean | sigma final mean | final min | final max | clip fraction mean | clipped coords |
|---|---|---|---|---|---|---|
| 100 | 1.000000 | 1.009801 | 0.700685 | 1.419637 | 0.0000 | 0 |
| 101 | 1.000000 | 1.007388 | 0.647369 | 1.628308 | 0.0000 | 0 |
| 102 | 1.000000 | 1.016472 | 0.617724 | 1.492901 | 0.0000 | 0 |
| 103 | 1.000000 | 1.008455 | 0.662769 | 1.452325 | 0.0000 | 0 |
| 104 | 1.000000 | 1.007184 | 0.648015 | 1.526347 | 0.0000 | 0 |
| 105 | 1.000000 | 1.000736 | 0.601967 | 1.403816 | 0.0000 | 0 |
| 106 | 1.000000 | 1.003646 | 0.679711 | 1.398292 | 0.0000 | 0 |
| 107 | 1.000000 | 1.009882 | 0.668575 | 1.400957 | 0.0000 | 0 |
| 108 | 1.000000 | 1.002662 | 0.655083 | 1.596554 | 0.0000 | 0 |
| 109 | 1.000000 | 1.011182 | 0.622120 | 1.445422 | 0.0000 | 0 |

- 10 个 run 的 `sigma_final_mean` 均值为 `1.007741`，逐 run 范围 `1.000736–1.016472`。
- 所有坐标的最终 sigma 范围为 `0.601967–1.628308`，仍在 `[0.5, 2.0]` 内；`clip_fraction_mean` 和 `clip_fraction_max` 全为 0，`clipped_coordinates_total=0`。
- `theta_final_norm` 均值 `9.703758`；`log_sigma_final_norm` 均值 `4.098741`。
- 开发集自适应方法的对应统计为：`sigma_final_mean` 均值 `1.006152`，范围 `0.595661–1.561812`，同样无裁剪。
- 这说明自适应分布在开发与最终两个阶段都基本停留在各向同性附近，没有发现强各向异性尺度；这与平台型目标、噪声梯度估计以及“自适应未明显优于随机”的结果一致。

## 4. 最终确认：三方法逐对比较

`B 胜/平/负` 以 B 的 objective 更低为胜；`mean delta` 为 `B - A`，负值表示 B 更好。

| comparison (A vs B) | n | A better | tie | B better | mean delta best (B-A) | median delta best | mean delta feasible | mean delta duplicate |
|---|---|---|---|---|---|---|---|---|
| random_sideways_vs_fixed_gaussian_es_sideways | 10 | 7 | 0 | 3 | 0.190234 | 0.250000 | 0.0177 | 0.0017 |
| random_sideways_vs_adaptive_diagonal_es_sideways | 10 | 3 | 1 | 6 | 0.010937 | -0.164062 | 0.0470 | 0.0046 |
| fixed_gaussian_es_sideways_vs_adaptive_diagonal_es_sideways | 10 | 2 | 3 | 5 | -0.179297 | -0.123047 | 0.0293 | 0.0029 |

## 5. 开发结果（seeds 42–46，单独展示）

开发结果来自 `f2_adaptive_es_summary.csv` 和 `f2_dev_per_seed.csv`，与最终结果分开；未把复用结果再次计入执行调用。

开发集逐 seed 结果：

| seed | method | best objective | regret | optimal | feasible | duplicate | elapsed s |
|---|---|---|---|---|---|---|---|
| 42 | random | -0.562500 | 0.437500 | no | 0.6278 | 0.0046 | 6.06 |
| 42 | fixed Gaussian ES | -0.750000 | 0.250000 | no | 0.6288 | 0.0060 | 7.28 |
| 42 | adaptive diagonal ES | -0.562500 | 0.437500 | no | 0.6684 | 0.0110 | 7.90 |
| 43 | random | -1.000000 | 0.000000 | yes | 0.6376 | 0.0030 | 6.05 |
| 43 | fixed Gaussian ES | -0.750000 | 0.250000 | no | 0.6540 | 0.0058 | 7.25 |
| 43 | adaptive diagonal ES | -0.562500 | 0.437500 | no | 0.6944 | 0.0100 | 7.76 |
| 44 | random | -1.000000 | 0.000000 | yes | 0.6068 | 0.0046 | 6.07 |
| 44 | fixed Gaussian ES | -0.500000 | 0.500000 | no | 0.6326 | 0.0060 | 7.30 |
| 44 | adaptive diagonal ES | -0.500000 | 0.500000 | no | 0.6656 | 0.0114 | 7.74 |
| 45 | random | -0.421875 | 0.578125 | no | 0.6304 | 0.0046 | 6.02 |
| 45 | fixed Gaussian ES | -0.562500 | 0.437500 | no | 0.6318 | 0.0062 | 52.81 |
| 45 | adaptive diagonal ES | -0.316406 | 0.683594 | no | 0.6588 | 0.0076 | 7.55 |
| 46 | random | -1.000000 | 0.000000 | yes | 0.6292 | 0.0052 | 52.23 |
| 46 | fixed Gaussian ES | -1.000000 | 0.000000 | yes | 0.6482 | 0.0074 | 57.10 |
| 46 | adaptive diagonal ES | -0.562500 | 0.437500 | no | 0.6688 | 0.0102 | 7.62 |

开发集汇总：

| method | n | mean best | std best | median best | best success | mean regret | std regret | median regret | mean feasible | mean duplicate | mean elapsed s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 5 | -0.796875 | 0.282549 | -1.000000 | 3 | 0.203125 | 0.282549 | 0.000000 | 0.6264 | 0.0044 | 15.28 |
| fixed Gaussian ES | 5 | -0.712500 | 0.195656 | -0.750000 | 1 | 0.287500 | 0.195656 | 0.250000 | 0.6391 | 0.0063 | 26.35 |
| adaptive diagonal ES | 5 | -0.500781 | 0.106563 | -0.562500 | 0 | 0.499219 | 0.106563 | 0.437500 | 0.6712 | 0.0100 | 7.71 |

开发集的 `elapsed` 是墙钟时间，受机器负载影响：seeds 45/46 的 random/fixed 分别约 52/57 s，而 seeds 42–44 约 6–7 s；方法比较以 objective/regret 为准，不用 elapsed 做方法优劣判断。

开发集逐对比较：

| comparison (A vs B) | n | A better | tie | B better | mean delta best (B-A) | median delta best | mean delta feasible | mean delta duplicate |
|---|---|---|---|---|---|---|---|---|
| random_sideways_vs_fixed_gaussian_es_sideways | 5 | 2 | 1 | 2 | 0.084375 | 0.000000 | 0.01272 | 0.00188 |
| random_sideways_vs_adaptive_diagonal_es_sideways | 5 | 4 | 1 | 0 | 0.296094 | 0.437500 | 0.04484 | 0.00564 |
| fixed_gaussian_es_sideways_vs_adaptive_diagonal_es_sideways | 5 | 4 | 1 | 0 | 0.211719 | 0.187500 | 0.03212 | 0.00376 |

## 6. 图与文件

| 图/表 | 文件 | 配置/范围 |
|---|---|---|
| 最终 per-run 指标 | `f2_final_per_seed.csv` | `f2_final_config.json`，seeds 100–109 |
| 最终汇总 | `f2_final_aggregate.csv` | 同上 |
| 最终逐对比较 | `f2_final_comparisons.csv`、`f2_final_comparisons_aggregate.csv` | 同上 |
| 最终 regret 曲线（每 seed） | `f2_final_regret.png` | 同上 |
| 最终 regret 中位数/IQR | `f2_final_regret_aggregate.png` | 同上 |
| 最终 sigma 轨迹 | `f2_final_sigma_trajectory.png` | 自适应方法，`f2_final_config.json` |
| 最终自适应 sigma 明细 | `f2_final_sigma_summary.csv` | 自适应 10 个 run，来自 `f2_final_summary.csv` |
| 开发 per-seed | `f2_dev_per_seed.csv` | 开发 seeds 42–46 |
| 开发 vs 最终 | `f2_dev_vs_final.png`、`f2_dev_vs_final_aggregate.csv` | 开发 seeds 42–46 vs 最终 100–109 |
| 开发逐对比较 | `f2_dev_comparisons.csv`、`f2_dev_comparisons_aggregate.csv` | `f2_adaptive_es_summary.csv` |
| 校验 | `f2_final_validation.json` | 最终 30 个 run |
| 调用账目 | `f2_final_call_account.json`、`f2_final_call_ledger.json` | 最终 + 开发 |

补充：3.1 和 5 的逐 seed/sigma 明细表由冻结 CSV 计算，未新增 f2 评分调用。

## 7. 真实评分账目

| item | real f2 calls |
|---|---|
| 最终确认：计划 | 150000 |
| 最终确认：实际新增执行 | 150000 |
| 最终确认：复用结果 | 0 |
| 开发：权威一轮新调用 | 25600 |
| 开发：门槛前等价一轮新调用 | 25600 |
| 开发：累计实际新调用 | 51200 |
| 开发：复用结果（未执行） | 50000 |
| 累计实际新增执行 | 201200 |
| 累计复用结果（不计入执行） | 50000 |
| 累计代表总调用 | 251200 |

复用结果只作为已代表的历史结果展示，**不会再次加入累计实际执行调用**。

范围说明：上表的 `201200` 是“自适应对照 + 最终确认”的主比较账目，不包含 plateau 严格组/pilot，也不包含代理/双模型实验。代理主实验/诊断/失败启动的独立账目为 `12820` 次实际调用（`5000` 共享初始化 + `2000` 代理主实验新增 + `720` pilot + `5100` 失败启动）；双模型开发为 `2000` 次新增（`5000` 共享初始化复用）。这些数字不与上表相加，避免跨实验重复计算；各实验的完整账目见 `f2_surrogate_report.md`、`f2_two_model_development_report.md` 等文件。

## 8. 备注与限制

- 最终 seeds 100–109 是同一 f2 实例上的搜索重复，不能把 10 个 seed 解释为 10 个任务实例；统计不确定性只覆盖搜索随机性。
- 所有方法使用相同初始化序列和相同 5000 次预算；初始化序列由固定的 f2 实例决定。
- 开发结果与最终结果分开报告；最终结果未用于调参。
- 自适应方法只学习逐坐标 `log_sigma`，初始 `theta=0`、`sigma=1`，裁剪区间 `[0.5, 2.0]`。

