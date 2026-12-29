# Reproduction code — The Marginal Trap of Proxy Metrics

**Paper:** The Marginal Trap of Proxy Metrics: Predictive Validity Is Not Optimization Validity
**Manuscript:** Access-2026-66055 (IEEE Access)
**Author:** Minglang Li (Southwest Jiaotong University)
**Repository:** https://github.com/QingQueFans/marginal-trap-proxy-metrics

> Code and data for *The Marginal Trap of Proxy Metrics: Predictive Validity Is Not Optimization Validity* (IEEE Access, under review; manuscript Access-2026-66055). CPU only — no GPU, no Isaac Sim, no deep-learning framework required.

## Environment

```bash
pip install -r requirements.txt      # numpy / scipy / h5py
```

Python 3.9 or later.

## Data

| File | Content |
|---|---|
| `data/imle_test_data_20260814_144816.hdf5` | Main dataset: 48 Franka demonstrations × 52 frames × 7 joints |
| `data/joint_trajectory_dataset.hdf5` | Second dataset: 72 × 16 frames × 7 joints |

Both datasets are joint-angle trajectories (rad) collected by teleoperation in Isaac Sim. The 48 demonstrations in the main dataset share the same initial pose.

## Running

```bash
cd scripts
python exp1_giant_threshold.py     # ~3 min
python exp2_antiproxy.py           # ~2 min
python exp3_submodular.py          # < 1 min
python exp4_regret.py              # ~10 min (includes exhaustive search)
python exp5_identity.py            # ~5 min
python exp6_noise.py               # ~1 min
python exp7_bound_general.py       # ~1 min
python exp8_second_dataset.py      # ~1 min
python exp9_table4.py              # ~1 min
python exp10_table2_kappa.py       # immediate
python exp11_interp_test.py        # < 1 min
```

Results are written to `results/`. All scripts use fixed random seeds.

## Paper tables → scripts → results

| Table | Content | Script | Result file | Reproduced |
|---|---|---|---|---|
| I | Marginal correlation / WS / confidence intervals | `exp1_giant_threshold.py` | `giant_threshold.json` | ✅ 0.798 / 0.863 / 0.2% / 20.0% |
| II | κ versus K | `exp10_table2_kappa.py` | `giant_threshold.json` | ✅ 19.2 / 19.0 / 5.0 / 3.9 / 2.0% |
| III | Theorem 2 (64 queries) | `exp7_bound_general.py` + `exp8_second_dataset.py` | `bound_general.json`, `theorem2_second.json` | ✅ |
| IV | Theorem 3 (120 queries) | `exp9_table4.py` | `table4_consistent.json` (Table IV value) | ⚠ see Note 1 |
| V | Coverage versus connectivity | `exp2_antiproxy.py` | `antiproxy.json` | ✅ −0.284 / −0.206 / −0.199 / −0.228 / −0.330 |
| VI | Frame spacing / internal connectivity | `exp11_interp_test.py` + `exp5_identity.py` | `interp_test.json`, `identity_condition.json` | ✅ 0.313 / 0.079 / 0.039; 2% / 85% / 100% |
| VII | Theorem 4 condition check | `exp5_identity.py` + earlier extended experiment (Table 19) | `identity_condition.json` | ⚠ see Note 2 |
| VIII | Submodularity | `exp3_submodular.py` | `submodular_faithful.json` | ✅ 0.0% violations; greedy ratio 0.974 / 0.976 / 0.956 |
| IX | Selection regret | `exp4_regret.py` | `regret.json` | ✅ 25.9–36.1% / 14.3–20.0% / 2.4–4.4% / 40.4–42.9% |

### Note 1 (Table IV)

The values in Table IV are taken from `results/table4_consistent.json`. `exp9_table4.py` reruns the same definitions (120 random point pairs, 15 repetitions). The method and the conclusion agree (Σπ(c)² approaches Rout, πmax² ≤ Rout ≤ πmax, and g systematically overestimates πmax), but the numerical values differ in the second decimal place because of random sampling. Two related scripts (`simpson_theorem2.py` / `simpson_theorem3.py`) define π slightly differently (whether multi-component anchors are counted); this repository follows the convention of `table4_consistent.json`.

### Note 2 (Table VII)

The "selected endpoint ∈ C(s₀)" and "identity error" columns of Table VII come from the earlier extended experiment (Table 19), which also tabulated unselected endpoints. The generating script was not kept separately; `identity_condition.json` provides the other side of the same phenomenon: with interpolation ×1/×2 the identity error is nonzero (13.0 / 1.37), and with ×4/×8 it is zero. The condition criterion is unchanged.

## Implementation conventions

**Reachability definition:** treat demonstration points as graph vertices and connect two points whose distance is below ε. A query (s, t) is routable if and only if all points in the ε-neighborhoods of s and t lie in the same connected component (multi-anchor attachment). Attaching only the nearest point makes the objective non-monotone (see the interp1 error in `exp5_identity.py`).

**Normalization:** all experiments z-score each joint before computing distances.

**Default ε:** 0.5, unless stated otherwise.

## License

Code and data are released under the MIT License; see `LICENSE`.

## Citation

```bibtex
@misc{Li2026MarginalTrap,
  author = {Minglang Li},
  title  = {The Marginal Trap of Proxy Metrics: Predictive Validity Is Not Optimization Validity},
  year   = {2026},
  note   = {Code and data: https://github.com/QingQueFans/marginal-trap-proxy-metrics}
}
```

If the paper is accepted, please cite the published version.
