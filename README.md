# 复现代码 — The Marginal Trap of Proxy Metrics

**论文**：The Marginal Trap of Proxy Metrics: Predictive Validity Is Not Optimization Validity
**稿件号**：Access-2026-66055（IEEE Access）
**作者**：Minglang Li（西南交通大学）
**仓库**：https://github.com/QingQueFans/marginal-trap-proxy-metrics

> Code and data for *The Marginal Trap of Proxy Metrics: Predictive Validity Is Not Optimization Validity* (IEEE Access, under review; manuscript Access-2026-66055). CPU only — no GPU, no Isaac Sim, no deep-learning framework required.

本目录是论文全部实验的复现代码与数据。**CPU 即可运行**，无需 GPU、无需 Isaac Sim、无需深度学习框架。

---

## 一、环境

```bash
pip install -r requirements.txt      # numpy / scipy / h5py
```

Python 3.9 及以上。

## 二、数据

| 文件 | 内容 |
|---|---|
| `data/imle_test_data_20260814_144816.hdf5` | 主数据集：48 条 Franka 示教 × 52 帧 × 7 关节 |
| `data/joint_trajectory_dataset.hdf5` | 第二数据集：72 条 × 16 帧 × 7 关节 |

两套数据都是关节角轨迹（rad），在 Isaac Sim 中由遥操作采集。主数据集的 48 条示教共享同一初始位姿。

## 三、运行

```bash
cd scripts
python exp1_giant_threshold.py     # 约 3 分钟
python exp2_antiproxy.py           # 约 2 分钟
python exp3_submodular.py          # < 1 分钟
python exp4_regret.py              # 约 10 分钟（含穷举）
python exp5_identity.py            # 约 5 分钟
python exp6_noise.py               # 约 1 分钟
python exp7_bound_general.py       # 约 1 分钟
python exp8_second_dataset.py      # 约 1 分钟
python exp9_table4.py              # 约 1 分钟
python exp10_table2_kappa.py       # 即时
python exp11_interp_test.py        # < 1 分钟
```

结果写入 `results/`。所有脚本使用固定随机种子。

## 四、论文表 → 脚本 → 结果

| 表 | 内容 | 脚本 | 结果文件 | 复现 |
|---|---|---|---|---|
| I | 边际相关 / WS / 置信区间 | `exp1_giant_threshold.py` | `giant_threshold.json` | ✅ 0.798 / 0.863 / 0.2% / 20.0% |
| II | κ 随 K | `exp10_table2_kappa.py` | `giant_threshold.json` | ✅ 19.2 / 19.0 / 5.0 / 3.9 / 2.0% |
| III | 定理 2（64 查询） | `exp7_bound_general.py` + `exp8_second_dataset.py` | `bound_general.json`, `theorem2_second.json` | ✅ |
| IV | 定理 3（120 查询） | `exp9_table4.py` | `table4_consistent.json`（对应论文 Table IV） | ⚠ 见注 1 |
| V | 覆盖 vs 连通性 | `exp2_antiproxy.py` | `antiproxy.json` | ✅ −0.284 / −0.206 / −0.199 / −0.228 / −0.330 |
| VI | 帧间距 / 内部连通 | `exp11_interp_test.py` + `exp5_identity.py` | `interp_test.json`, `identity_condition.json` | ✅ 0.313 / 0.079 / 0.039；2% / 85% / 100% |
| VII | 定理 4 条件验证 | `exp5_identity.py` + 早期扩展实验（Table 19） | `identity_condition.json` | ⚠ 见注 2 |
| VIII | 次模性 | `exp3_submodular.py` | `submodular_faithful.json` | ✅ 0.0% 违反；贪心比 0.974 / 0.976 / 0.956 |
| IX | 选择遗憾 | `exp4_regret.py` | `regret.json` | ✅ 25.9–36.1% / 14.3–20.0% / 2.4–4.4% / 40.4–42.9% |

### 注 1（表 IV）

Table IV 的数值来自 `results/table4_consistent.json`。`exp9_table4.py` 用同一套定义重跑（120 个随机点对、15 次重复），**方法与结论一致**（Σπ(c)² 逼近 Rout、πmax² ≤ Rout ≤ πmax、g 系统性高估 πmax），但数值因随机抽样不同而在小数点后两位有差异。两个相关脚本 `simpson_theorem2.py` / `simpson_theorem3.py` 定义的 π 略有不同（多分量锚点是否计入），本仓库采用 `table4_consistent.json` 的口径。

### 注 2（表 VII）

表 VII 的"选中终点 ∈ C(s₀)"与"等式误差"两列来自早期扩展实验（Table 19），该实验同时统计了未选中终点。生成脚本未单独保留；`identity_condition.json` 给出同一现象的另一侧证据：插值 ×1/×2 时等式误差非零（13.0 / 1.37），×4/×8 时归零。**条件判据不变**。

## 五、关键实现约定

**可达性定义**：把示教点视为图的顶点，距离小于 ε 的两点连边。查询 (s, t) 可达，当且仅当 s、t 各自 ε 邻域内的**所有**点落在同一个连通块里（多锚点接入）。若只取最近点接入，目标函数不单调（见 `exp5_identity.py` 中 interp1 的误差）。

**归一化**：所有实验统一将关节角做逐关节 z-score 归一化后再计算距离。

**ε 的默认值**：0.5（除非表里另有说明）。

## 六、许可

代码与数据以 **MIT License** 发布，见 `LICENSE`。

## 七、引用

```bibtex
@misc{Li2026MarginalTrap,
  author = {Minglang Li},
  title  = {The Marginal Trap of Proxy Metrics: Predictive Validity Is Not Optimization Validity},
  year   = {2026},
  note   = {Code and data: https://github.com/QingQueFans/marginal-trap-proxy-metrics}
}
```

若论文接收，请优先引用正式出版的论文版本。
