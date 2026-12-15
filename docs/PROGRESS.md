# 进度报告：f2 最终确认与 Pythia-410M 最小检查

## 1. 结论摘要

- f2 最终确认已完整存在并通过只读校验：30 个 run、150000 行 history、每 seed 三方法共享初始化、ledger 记录 150000 次历史新调用。
- 按“已有完全匹配且完整的结果则验证后跳过”的规则，**本轮没有重跑最终确认，也没有新增最终确认 f2 调用**。最终确认的历史实际调用为 150000，本次复用 0，ledger 调用 1 次。
- 开发阶段和最终阶段仍是同一个 f2 实例 `random_seed=50494` 上的搜索重复；seeds 100–109 不是 10 个任务实例。
- 16 维主梯度检查没有重跑；已有 `f2_adaptive_es_gradient_checks_lowdim.json` 仍为通过记录，代码哈希与冻结配置记录一致。1024 维结果只保留为高维方差诊断。
- Pythia-410M 最小检查完成了本地模型加载、Transformers 生成、严格 JSON 解析和 f2 oracle 打分。**加载/生成接口成功**，但 base Pythia-410M 的候选质量不足：默认仓库 prompt 为 0/16 可解析；低温度 instruction 诊断也只有 0 个改进候选。该检查不能作为方法优越性的证据。
- 本轮未启动完整 SFT、MargE、vLLM、多轮 pipeline，也未运行其他同学的 ES 实验。未修改 `llome-replication/` 和已有最终结果。

## 2. 最终确认：完成情况与调用账目

### 完成情况

| 项目 | 结果 |
|---|---|
| f2 实例 | `random_seed=50494` |
| seeds | 100–109，同一实例上的搜索重复 |
| 方法 | `random_sideways`、`fixed_gaussian_es_sideways`、`adaptive_diagonal_es_sideways` |
| run 数 | 30 |
| 每 run 预算 | 5000 次真实评分，含初始化和重复/不可行候选 |
| history 行数 | 150000 |
| sigma history 行数 | 6250 |
| 每 seed 初始化序列数 | 1 |
| 历史完成时间 | 2026-12-07T14:56:57Z（ledger 记录） |
| 最终校验 | `final_confirmation/verification.json` 中 `all_passed=true` |
| 最终配置 canonical hash | `43cf28e9506958f226fc9df1d708d5c8b7bb3f271ffada27b8fbc0eea7db3040` |
| 最终配置 raw SHA256 | `e99e4d1ab57ff37022ef8027ef2743a27abd8c60ad7728704e0ed85d032410c9` |
| 开发冻结配置 raw SHA256 | `0de78d834d42ef3bf9cab14303b2f7309ba3515bdc1c84d89d731f798671c1c5` |

### 调用账目（严格分开）

| 类别 | 新调用 | 复用结果 | 说明 |
|---|---:|---:|---|
| 最终确认（历史已完成） | 150000 | 0 | ledger 1 次；本轮未重跑 |
| 最终确认（本轮） | 0 | 0 | 只读校验，跳过完整结果 |
| 开发阶段（历史） | 25600 | 50000 | 另有 earlier equivalent round 25600；累计实际新调用 51200 |
| 最小 Pythia 检查（本轮，单独计） | 2 | 8 个起始分数 + 10 次 oracle cache hit | 不加入最终确认的 150000 |

开发/最终/最小检查的调用不混算。最终确认的 150000 是历史实际执行，不是本次审计新增。

## 3. 最终三方法比较

### 3.1 逐 seed best objective（越低越好）

| seed | random | fixed Gaussian ES | adaptive diagonal ES |
|---:|---:|---:|---:|
| 100 | -0.421875 | -0.750000 | -0.562500 |
| 101 | -0.562500 | -0.750000 | -0.750000 |
| 102 | -0.750000 | -0.421875 | -1.000000 |
| 103 | -0.562500 | -0.750000 | -0.750000 |
| 104 | -1.000000 | -0.750000 | -0.750000 |
| 105 | -1.000000 | -0.421875 | -0.375000 |
| 106 | -1.000000 | -0.316406 | -0.562500 |
| 107 | -0.750000 | -0.500000 | -0.750000 |
| 108 | -0.750000 | -0.421875 | -1.000000 |
| 109 | -0.562500 | -0.375000 | -0.750000 |

### 3.2 均值、标准差、中位数和最优次数

| 方法 | n | 均值 | 标准差 | 中位数 | objective=-1 次数 | 均值 regret | 均值 feasible ratio | 均值 duplicate ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 10 | -0.735938 | 0.210464 | -0.750000 | 3 | 0.264062 | 0.621540 | 0.004700 |
| fixed Gaussian ES | 10 | -0.545703 | 0.181584 | -0.460938 | 0 | 0.454297 | 0.639240 | 0.006360 |
| adaptive diagonal ES | 10 | -0.725000 | 0.191395 | -0.750000 | 2 | 0.275000 | 0.668560 | 0.009300 |

### 3.3 成对比较

“A better / tie / B better”按逐 seed objective 比较；delta 为 `B - A`，**负值表示 B 更好**。

| 比较 A vs B | A better | tie | B better | 均值 delta best | 中位数 delta best | 均值 delta feasible | 均值 delta duplicate |
|---|---:|---:|---:|---:|---:|---:|---:|
| random vs fixed | 7 | 0 | 3 | +0.190234 | +0.250000 | +0.017700 | +0.001660 |
| random vs adaptive | 3 | 1 | 6 | +0.010937 | -0.164062 | +0.047020 | +0.004600 |
| fixed vs adaptive | 2 | 3 | 5 | -0.179297 | -0.123047 | +0.029320 | +0.002940 |

读法：

- random 明显优于 fixed（7/10，均值 delta 为 +0.190）。
- adaptive 明显优于 fixed（5/10，均值 delta 为 -0.179）。
- random 与 adaptive 混合：adaptive 在 6/10 个 seed 上更好，且成对中位 delta 为 -0.164；但 random 的均值略好（-0.7359 vs -0.7250），两者中位数都为 -0.750。不能据此宣称 adaptive 稳定优越。

### 3.4 开发阶段（单独展示，不要和最终混合）

| 方法 | n | 均值 | 标准差 | 中位数 | objective=-1 次数 |
|---|---:|---:|---:|---:|---:|
| random | 5 | -0.796875 | 0.282549 | -1.000000 | 3 |
| fixed Gaussian ES | 5 | -0.712500 | 0.195656 | -0.750000 | 1 |
| adaptive diagonal ES | 5 | -0.50078125 | 0.106563 | -0.562500 | 0 |

开发阶段成对比较：

- adaptive vs random：0 better / 1 tie / 4 worse，均值 delta `+0.296094`。
- adaptive vs fixed：0 better / 1 tie / 4 worse，均值 delta `+0.211719`。

开发阶段 adaptive 更差；最终阶段 adaptive 对 fixed 转为更好，对 random 仍是混合结果。两阶段使用同一实例但不同搜索重复，不能把最终改善直接解释为方法本身稳定变强。

### 3.5 sigma 更新

- 10 个最终 adaptive seed 的 `sigma_final_mean` 约为 1.0027–1.0165，初始均为 1.0；每 seed 的 bound clipping 为 0。
- 因此准确表述是：**sigma 参数发生了更新**，不是“sigma 确实发生了学习”；最终结果也没有证明该方法优于 random。

## 4. Pythia-410M 最小加载/生成检查

### 4.1 模型与环境

| 项目 | 值 |
|---|---|
| 模型 | `EleutherAI/pythia-410m`，revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` |
| 权重 | `model.safetensors`，911373632 bytes，SHA256 `3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b` |
| 下载校验 | `model_manifest.json` 中 `all_passed=true` |
| 独立环境 | `.venv_llm410`，Python 3.11.7 |
| 关键包 | torch 2.3.1+cu121、transformers 4.41.2、CUDA 12.1 |
| GPU | NVIDIA RTX 3060 Laptop GPU，6 GB，driver 576.52 |
| 峰值显存 | 低温度主诊断 1868.2 MiB；默认 instruction 1841.5 MiB；repo prompt 1811.2 MiB |
| 加载时间 | 主诊断 3.40 s |
| 生成时间 | 主诊断 12.75 s / 8 prompts，均值 1.59 s/prompt |

### 4.2 输入与方法

- 从已有 f2 final history 中选取 8 个**可行且互不相同**的起始序列；分数直接复用，不重新打分。
- 同一 f2 实例：`random_seed=50494`。
- 每个起始序列生成 2 个候选，batch size 1。
- 复用仓库的本地 Pythia 加载器、`<inc> [sequence]` prompt、严格 `parse_sequence` 解析器和生产 `f2_plateau_search.make_fn` oracle。
- 与共享 baseline 的差异：共享 iterative generation 默认 greedy、1 个返回；本检查为了得到 2 个候选使用 sampled decoding。另做了 instruction prompt 和低温度诊断；低温度只是诊断，不是调参结论。

### 4.3 三次诊断结果

| 诊断 | prompt / 采样 | 候选尝试 | 解析成功 | 解析失败 | within-prompt 重复 | 重复输入 | 新 oracle 调用 | oracle cache hit | 可行 | 改进 / tie / worse / 不可行 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 仓库 prompt | `<inc> [...]`，T=0.8，top-p=0.95，128 tokens | 16 | 0 | 16 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 / 0 |
| instruction prompt | 仓库 ablation instruction，T=0.8，top-p=0.95，128 tokens | 16 | 1 | 15 | 0 | 0 | 1 | 0 | 1 | 0 / 1 / 0 / 0 |
| instruction prompt，低温度诊断 | 同上，T=0.3，top-p=0.9，160 tokens | 16 | 11 | 5 | 4 | 6 | 1 | 10 | 6 | 0 / 6 / 0 / 5 |

三次合计：24 次模型生成调用、48 个候选尝试、12 次严格解析成功、36 次解析失败、10 次 oracle cache hit、**2 次实际新增 oracle 调用**。两个新增调用中，一个是可行 tie，一个是不可行；没有改进。起始序列的 8 个分数复用已有 history。

低温度主诊断的逐 start 结果：

| start | 起始 objective | 解析成功 | 可行 | 不可行 | 改进 | tie | worse | 解析失败 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -0.421875 | 1 | 1 | 0 | 0 | 1 | 0 | 1 |
| 1 | -0.421875 | 2 | 0 | 2 | 0 | 0 | 0 | 0 |
| 2 | -0.421875 | 2 | 2 | 0 | 0 | 2 | 0 | 0 |
| 3 | -0.316406 | 2 | 1 | 1 | 0 | 1 | 0 | 0 |
| 4 | -0.281250 | 2 | 0 | 2 | 0 | 0 | 0 | 0 |
| 5 | -0.187500 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| 6 | -0.140625 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| 7 | -0.003906 | 2 | 2 | 0 | 0 | 2 | 0 | 0 |

### 4.4 解释

- **成功项**：本地权重加载、tokenizer、prompt 构造、Transformers 生成、严格解析、f2 oracle 接口和计时/显存记录均跑通。
- **失败项/限制**：base Pythia-410M 不是 instruction-tuned 模型。仓库 `<inc>` prompt 下 16 个候选全部无法严格解析；加 instruction wrapper 后默认采样仅 1/16 可解析；低温度虽达到 11/16，但 6 个是原序列复制、4 个 within-prompt 重复、5 个不可行，唯一新增可行候选也只是 tie。
- 因此应表述为：**加载和生成验证成功，但候选编辑质量未建立**；不能据此说 LLM 引导方法优于任何 baseline。
- 本轮没有启动 SFT/MargE/vLLM/多轮，也没有把其他仓库或同学的结果算作本项目结果。

### 4.5 后续最小实验建议

1. 优先：如果仓库已有 SFT/MargE 的 Pythia-410M checkpoint，直接用同一 8 个起始序列、每 start 2 个候选、batch size 1、严格 parser 和独立 oracle 账目复测；推理约 20 秒，加上加载约数秒。
2. 如果没有现成 checkpoint：做一次最小 LoRA SFT 诊断，用 500–1000 条 edit-pair 样本、1 epoch、LoRA rank 8–16、max length 256、gradient checkpointing、batch 1 + gradient accumulation。RTX 3060 6 GB 上估计 20–60 分钟训练，之后同样跑 16 候选评估。
3. 不启动完整 4-epoch SFT、9 轮 MargE 或全量多轮 pipeline；这些仍属于后续课程目标。

## 5. 未完成/未启动的课程目标

- 完整的 SFT → MargE → 多轮 LLM-guided pipeline 尚未在本轮运行。
- Pythia-410M 只完成了最小单步生成检查，未完成训练、未完成与 2.8B/其他 baseline 的完整对照。
- 最终确认只证明当前三方法在该实例/预算下的结果和账目完整；没有证明 adaptive 方法稳定优于 random。
- 其他学生的 ES 实验、完整 Slurm/vLLM/Triton/Linux-only 依赖未在本轮启动或安装。

## 6. 新增/修改文件

### 新增代码（仓库内，均在 `our_codes/`）

- `project2_6617_extracted/Project2-6617-changes-acceleration/our_codes/minimal_410m/download_model.py`
- `.../our_codes/minimal_410m/prepare_inputs.py`
- `.../our_codes/minimal_410m/generate.py`
- `.../our_codes/minimal_410m/score.py`

### 新增 final_confirmation 审计/汇总

- `final_confirmation/verify_final.py`
- `final_confirmation/summarize_final.py`
- `final_confirmation/make_manifest.py`
- `final_confirmation/collect_hardware.py`
- `final_confirmation/summarize_minimal_410m.py`
- `final_confirmation/README.md`
- `final_confirmation/PROGRESS.md`
- `final_confirmation/final_tables.md`
- `final_confirmation/provenance.json`
- `final_confirmation/hashes.txt` / `hashes.json`

### 新增结果/环境

- `final_confirmation/minimal_410m/` 下的报告、输入、raw outputs、parsed/scored JSONL、summary、model manifest、hardware 和日志。
- `.venv_llm410`（独立模型环境）。
- `project2_6617_extracted/Project2-6617-changes-acceleration/models/EleutherAI/pythia-410m/`（下载的权重和 tokenizer/config）。
- 复制的最终结果：`final_confirmation/aggregate/`、`final_confirmation/checkpoints/`、`final_confirmation/code/`、`final_confirmation/configs/`。

### 未修改

- 根目录已有 `f2_final_*` 结果和报告未改写。
- `llome-replication/` 未修改。
- 未安装完整集群 requirements，未强制 Slurm/vLLM/Triton。

## 7. 关键命令

以下命令在 `project2` 根目录执行；最小检查代码和模型位于解压后的仓库目录。

```powershell
# 只读校验最终确认
.venv\Scripts\python.exe final_confirmation\verify_final.py

# 生成最终紧凑表
.venv\Scripts\python.exe final_confirmation\summarize_final.py

# 下载固定 revision 的 Pythia-410M（只下载 safetensors/config/tokenizer）
.venv_llm\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m\download_model.py `
  --output-dir project2_6617_extracted\Project2-6617-changes-acceleration\models\EleutherAI\pythia-410m `
  --manifest final_confirmation\minimal_410m\model_manifest.json

# 8 个起始序列
.venv\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m\prepare_inputs.py `
  --history f2_final_seed100_random_sideways_history.csv `
  --output final_confirmation\minimal_410m\inputs.json --count 8

# 三种生成诊断（repo / instruction / low-temperature）
.venv_llm410\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m\generate.py `
  --model project2_6617_extracted\Project2-6617-changes-acceleration\models\EleutherAI\pythia-410m `
  --inputs final_confirmation\minimal_410m\inputs.json `
  --output-dir final_confirmation\minimal_410m --prompt-style repo

.venv_llm410\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m\generate.py `
  --model project2_6617_extracted\Project2-6617-changes-acceleration\models\EleutherAI\pythia-410m `
  --inputs final_confirmation\minimal_410m\inputs.json `
  --output-dir final_confirmation\minimal_410m\instruction --prompt-style instruction

.venv_llm410\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m\generate.py `
  --model project2_6617_extracted\Project2-6617-changes-acceleration\models\EleutherAI\pythia-410m `
  --inputs final_confirmation\minimal_410m\inputs.json `
  --output-dir final_confirmation\minimal_410m\instruction_lowtemp `
  --prompt-style instruction --temperature 0.3 --top-p 0.9 --max-new-tokens 160

# 用现有 f2 环境打分（复用的 start 分数不重复计费）
.venv\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m\score.py `
  --generations final_confirmation\minimal_410m\instruction_lowtemp\generations_raw.jsonl `
  --inputs final_confirmation\minimal_410m\inputs.json `
  --output-dir final_confirmation\minimal_410m\instruction_lowtemp `
  --f2-root C:\Users\离弦\Desktop\project2

# 汇总 + manifest
.venv_llm410\Scripts\python.exe final_confirmation\summarize_minimal_410m.py
.venv\Scripts\python.exe final_confirmation\make_manifest.py
```

## 8. 结果路径

- 最终确认审计：`final_confirmation/verification.json`
- 最终确认配置：`final_confirmation/final_config.json`
- 最终结果副本：`final_confirmation/aggregate/`、`final_confirmation/checkpoints/`
- 最终紧凑表：`final_confirmation/final_tables.md`
- 最终报告副本：`final_confirmation/aggregate/f2_final_report.md`
- 完整 hash：`final_confirmation/hashes.txt`、`hashes.json`
- 来源/账目：`final_confirmation/provenance.json`
- Pythia 报告：`final_confirmation/minimal_410m/REPORT.md`
- Pythia 汇总：`final_confirmation/minimal_410m/summary.json`
- Pythia 主诊断：`final_confirmation/minimal_410m/instruction_lowtemp/`
- 模型校验：`final_confirmation/minimal_410m/model_manifest.json`
- 硬件/环境：`final_confirmation/minimal_410m/hardware.json`

## 9. 2026-12-13 addendum: label audit and LoRA SFT diagnostic

- The 2026-12-07 run is retained but relabeled **"额外十个搜索种子的评估"**
  rather than an independent final confirmation. The recorded config/self-check
  times precede the run, but there is no external timestamp or view log proving
  a no-post-result-tuning process. See `final_confirmation/TIMELINE.md`.
- LoRA SFT diagnostic: 491 deduplicated strict-improvement edit pairs, 32
  reserved feasible evaluation starts (0 overlap), one epoch with rank 8,
  batch 1, accumulation 8, lr `1e-4`, `max_len=135` with no truncation. Training
  took 35.63 s and peaked at 1933.4 MiB VRAM.
- On all 32 starts: base parsed 0/32; SFT parsed 32/32, was feasible 32/32,
  but copied the input 32/32 times. Strict improvements: 0/32 for both. The 32
  SFT feasible outcomes are ties, not improvements; real fitness gain is 0.
- Oracle accounting for the diagnostic: 32 start scores reused (64 attempts),
  32 parsed-candidate cache hits, **0 new oracle calls**.
- Report: `final_confirmation/minimal_410m_sft/REPORT.md`; summary:
  `final_confirmation/minimal_410m_sft/evaluation_summary.json`.
