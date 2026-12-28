# CLEAR+ Production Module (`src/clear_plus.py`)

Unified, standalone production implementation of the Stage-C locked CLEAR+ recipes and pure order-scan controls (`M ∈ {2, 3}`), depending only on the Python standard library, `numpy`, and sibling modules (`src.core`, `src.recovery`, `src.scoring`). Legacy behavior of `budget()`, `CAPS`, `Grid`, `Window`, `scan`, `CLEAR`, `Late scan`, `Rank-Balance`, and `Balance scan` is unchanged.

## 0. Paper-to-Code Mapping

Direct lookup from canonical paper names (tables, figures, and prose) to `src.core.route(x, S, method=...)` API names and Stage-B/C identifiers:

| Paper Name | `route()` API Name | Stage-B/C ID | Core Mechanism & Parameters |
| :--- | :--- | :--- | :--- |
| **`Relay-Scan`** | `Scan-S5clip-GR` | `Scan_S5clip_GR` | Pure scan (no Pass-1 window); `s1_logodds` (`eta=1.0, lam+=0.8, lam-=0.2`, clip neg logit) + `Gated-Relay` (`M1, L1, Mr`) |
| **`CLEAR-Pro`** | `CLEAR-Pro` | `Pro_W1c_g0.5_gp` | `CF-Agree` (`W1c`) + `Prop-Cap` (`gE=0.5, c=0, cap_g=0.50b`) + `Ghost Pruning` + `s1_logodds` (`eta=1.0, lam+=0.8, lam-=0.2`, clip neg logit) + `Gated-Relay` + `Free-Joint` |
| **`CLEAR-Bal`** | `CLEAR-Pro-Bal` | `Pro_W1c_g0.75_gp` | `CF-Agree` (`W1c`) + `Prop-Cap` (`gE=0.75, c=0, cap_g=0.50b`) + `Ghost Pruning` + `s1_logodds` + `Gated-Relay` + `Free-Joint` |
| **`CLEAR-Zero`** | `CLEAR-Zero` | `CLEAR_Zero_W1c_g1_tP1_gp` | `CF-Agree` (`W1c`) + `Prop-Cap` (`gE=1.0, c=0, cap_g=0.50b, tP1=True`) + `Ghost Pruning` + `Signed-Lex` (`s5_signfix_lex`, **0** tunable weights) + `Gated-Relay` + `Free-Joint` |
| **`CLEAR-Eco`** | `CLEAR-Eco` | `Eco_W1f_skew_0.75b_gp` | `CF-Grid` (`W1f`) + `Skew-Filter` (`SymSkewGuard(z=2.0)`) + `Prop-Cap` (`gE=1.0, c=1.0, cap_g=0.75b`) + `Ghost Pruning` + `s1_logodds` + `Gated-Relay` + `Free-Joint` |
| `Signed-Lex scan` | `Scan-S5zero` | `Scan_S5zero` | Control: pure scan; `s5_signfix_lex` (**0** tunable weights), no Pass-3 recovery |
| `Clipped-Logit scan` | `Scan-S5clip` | `Scan_S5clip` | Control: pure scan; `s1_logodds` (`eta=1.0, lam+=0.8, lam-=0.2`, clip neg logit), no Pass-3 recovery |
| `Signed-Lex + Relay` | `Scan-S5zero-GR` | `Scan_S5zero_GR` | Control: pure scan; `s5_signfix_lex` (**0** tunable weights) + `Gated-Relay` (`M1, L1, Mr`) |
| `Tight-CLEAR` | *(legacy core)* | `CLEAR+T+obsA+e23(0.50b)` | Baseline: Tight window + obs. A + agreement order, `cap_g=0.50b` |
| `CLEAR (base)` | `CLEAR` | `CLEAR(orig)` | Legacy baseline: standard window, `cap_g=b` |
| `Agree scan` | *(baseline)* | `Agree_scan` | Pure order-scan baseline with raw agreement ranking |
| `Late scan` / `(obs. A)` | `Late scan` | `Late(orig)` / `Late(obsA)` | Late-stage-only monotone order-scan baselines |
| `Rank-Balance`† / `Balance scan`† | `Rank-Balance` / `Balance scan` | `Rank-Balance` / `Balance scan` | 3-stage 4-set-only baselines (undefined on 2-stage `Swap-S2`) |

Component term mapping: **`CF-Grid`** = `W1f` (`W1f_obsAB_s1agree`), **`CF-Agree`** = `W1h` (both local stages require agreement), **`Prop-Cap`** = `W4_prop` / `W4_prop_slack`, **`Gated-Relay`** = `GR(M1, L1, Mr)`, **`Free-Joint`** / **`Full-Joint`** = `J_free` / `J_full`, **`Skew-Filter (z=2)`** = `SymSkewGuard(z=2.0)`, **`Mono-Gate`** = `Gate-Obs` (`Track 3`), **`Conflict reuse (elim.)`** = `F1a_conflict_reuse`, **`Log-wealth gate (elim.)`** = `D5b_log_wealth`, **`Direction-suffix sign fix`** = `DIR_SUFFIX_RE` (untouched in `src/scoring.py`). Settings: `Primary (P0)` = `Primary/P0`, `Swap-S1` = `SwapS1/P0`, `Swap-S2` = `SwapS2/P0`, `Prompt-P1` = `Primary/P1`, `Prompt-P2` = `Primary/P2`.

## 1. Public API

- **Dispatcher (`src.core.route`)**: accepts any of the 8 unified method names without changing the signature or default behavior of `route(x, S, method=None, u=CAPS)`:
  ```python
  from src.core import route
  dec = route(x, S, method="CLEAR-Pro")
  ```
- **Cached router (`src.clear_plus.ClearPlusRouter`)**: reuse audit-independent caches across draws and optionally pass A4 5-sample probability margins (`p_(1) - p_(2) ∈ [0, 1]`, shape `(N, M)`):
  ```python
  from src.clear_plus import ClearPlusRouter, METHODS, LOCKED_METHODS
  router = ClearPlusRouter(x, method="CLEAR-Pro", sample_margin=margin)  # margin: (N, M) or None
  dec = router.run(S, b)  # b defaults to budget(len(S), CAPS); optional counts=... for Grid reuse
  ```
- **`sample_margin` handling**: `src.core.Batch` does not store A4 5-sample margins. When `sample_margin=None` (including calls through `route()`), `ClearPlusRouter` defaults margins to zeros of shape `(N, M)`, preserving exact LOO validity (`dom=0`), label-blindness, and masked-replay honesty. Passing `sample_margin` from `results/formula_search/sample_stats/*.npz` reproduces Stage C bit-for-bit.
- **Validation**: `ClearPlusRouter` validates `method ∈ SPECS`, `sample_margin` shape/finiteness/range `[0, 1]`, non-empty feasible Pass-1 set, zero structural conflicts in `ConflictFreeLocalGrid`, and all-zero fallback row `table[-1] == 0`.

## 2. Locked Formulas & Controls

All 8 methods share observable-only `need`/`valid_mask` (`use_obsA_fin=True` on FinQA/FinanceBench via `loss[:, q, 1]`, `use_obsAB_ag=True` on AGNews via `pred[:, q-1] ∈ {"Sports", "Business"}`, `filter_invalid=True` excluding empty predictions), `alpha=0.5` Beta-smoothed self-consistency `q_j = (5*s_j + 0.5) / 6`, `margin[:, -1]` tie-breaking before `tie_keys(N)`, and (for `clear` methods) the conflict-free local-only Pass-1 grid `W1f` (`ConflictFreeLocalGrid`, `tight=True`, `shared_res=True`) plus zero-extra-call `J_free` Joint recovery on already-called unresolved items.

| Method | Stage-C ID | Group | Pass-1 Grid / Skew Guard | Pass-1 Cap (`cap1`) | Ordering | Recovery | Tunable Weights |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| `Scan-S5clip-GR` | `Scan_S5clip_GR` | Locked | None (pure scan) | — | `s1_logodds` (`eta=1.0`, `lam+=0.8`, `lam-=0.2`, clip neg logit) | `GR(M1, L1, Mr)` | `lam+, lam-, eta` |
| `CLEAR-Pro` | `Pro_sM_W1f_g0.5_s0` | Locked | `W1f` (CA) | `W4_prop(gE=0.5, c_slack=0, cap_g=0.50b, tP1=False)` | `s5_sM_clip` (`s_M` primary, `eta=2.0`, `lam+=0.8`, `lam-=0.2`, clip neg) | `GR(M1, L1, Mr) + J_free` | `lam+, lam-, eta, gE` |
| `CLEAR-Pro-Bal` | `Pro_W1f_g0.75_s0` | Locked | `W1f` (CA) | `W4_prop(gE=0.75, c_slack=0, cap_g=0.50b, tP1=True)` | `s1_logodds` (`eta=1.0`, `lam+=0.8`, `lam-=0.2`, clip neg logit) | `GR(M1, L1, Mr) + J_free` | `lam+, lam-, eta, gE` |
| `CLEAR-Zero` | `CLEAR_Zero_W4g1_tP1` | Locked | `W1f` (CA) | `W4_prop(gE=1.0, c_slack=0, cap_g=0.50b, tP1=True)` | `s5_signfix_lex` (`s_M` lex + signed `q_j` from `M-2..0`) | `GR(M1, L1, Mr) + J_free` | **0** |
| `CLEAR-Eco` | `Eco_W1f_skew_0.75b` | Locked | `W1f` + `SymSkewGuard(z=2.0)` | `W4_prop_slack(gE=1.0, c_slack=1.0, cap_g=0.75b, tP1=False)` | `s1_logodds` (`eta=1.0`, `lam+=0.8`, `lam-=0.2`, clip neg logit) | `GR(M1, L1, Mr) + J_free` | `lam+, lam-, eta, z, c_slack` |
| `Scan-S5clip` | `Scan_S5clip` | Control | None (pure scan) | — | `s1_logodds` (`eta=1.0`, `lam+=0.8`, `lam-=0.2`, clip neg logit) | None | `lam+, lam-, eta` |
| `Scan-S5zero` | `Scan_S5zero` | Control | None (pure scan) | — | `s5_signfix_lex` | None | **0** |
| `Scan-S5zero-GR` | `Scan_S5zero_GR` | Control | None (pure scan) | — | `s5_signfix_lex` | `GR(M1, L1, Mr)` | **0** |

Notes on exact Stage-B/C parity:
- **`CLEAR-Eco` Pass-1 cap**: `cap_global_mode="0.75b"` sets `cap_g = floor(0.75 * b + 1e-12)` for **all three channels** `(E, A, B)`. Only channel `E` (index `0`) receives the proportional binomial-slack cap `min(cap_g[0], floor(1.0 * b_0 * p_k + 1.0 * sqrt(b_0 * p_k * (1 - p_k)) + 1e-12))`; channels `A` and `B` remain at `cap_g[1]` and `cap_g[2]` because `tP1=False`.
- **`tP1=True` (`CLEAR-Pro-Bal`, `CLEAR-Zero`)**: applies proportional capping `min(cap_g[r], floor(b_r * p_k + 1e-12))` to tight non-observable channels (`not ((CAPS[r] > 0.05) or (task in FIN and r == 1))`).
- **`SymSkewGuard(z=2.0)` (`CLEAR-Eco`)**: for `task ∈ CLASSES`, flags class `c` iff every local stage `j ∈ 0..M-2` has `mean(pred[:, j] == c) > 1/K_c + z * sqrt((1/K_c)(1 - 1/K_c)/N)`, excluding `pred[:, M-2] == c` from Pass-1 local exits. Unlabeled and permutation-symmetric.
- **`GR(M1, L1, Mr)`**: Pass 2a admits late stage `M` on `valid & obsA==0 & obsAB==0 & s_M==1`, Pass 3 admits local stage `M-1` on `valid & obsA==0 & obsAB==0 & s_{M-1}==1`, and Pass 5 admits remaining valid items at stage `M`, with exact optimistic call pruning on both late passes.
- **No `experiments_zero_fit` imports**: `src/clear_plus.py` is fully standalone.

## 3. Verification Results (`scripts/verify_clear_plus.py`)

Command:
```powershell
$env:PYTHONUTF8="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
D:\Paseo\Projects\clear\code\.venv\Scripts\python.exe -B code/scripts/verify_clear_plus.py
```

Total runtime: **153.5s** (exit code `0`).

### 3.1 Exact Reproduction (`seed=2027, 500 draws`, `sample_stats` loaded)

Verified against `results/formula_search/stageC/summary_500.csv` (16 setting-method rows) and `by_task_500.csv` (80 task-method rows):
- **`max|ΔSaved%| = 0.00e+00`** (threshold `< 1e-4`)
- **`max|ΔTok%| = 0.00e+00`** (threshold `< 1e-4`)
- **`max|Δ$/1k| = 0.00e+00`** (threshold `< 1e-4`)

| Method | Primary/P0 Saved% | Primary/P0 Tok% | Primary/P0 $/1k | SwapS2/P0 Saved% | SwapS2/P0 Tok% | SwapS2/P0 $/1k | `|ΔSumSaved|` | Stage-C 5-set Mean5% | Stage-C 5-set Tok% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `Scan-S5clip-GR` | 57.813% | 15.343% | 27.891 | 56.600% | 14.188% | 28.629 | `0.00e+00` | 58.87% | 14.92% |
| `CLEAR-Pro` | 57.654% | 31.368% | 23.613 | 56.251% | 22.439% | 26.452 | `0.00e+00` | 58.69% | 29.82% |
| `CLEAR-Pro-Bal` | 57.514% | 36.073% | 22.343 | 56.167% | 25.268% | 25.687 | `0.00e+00` | 58.62% | 34.18% |
| `CLEAR-Zero` | 57.369% | 38.056% | 21.874 | 55.972% | 24.791% | 26.067 | `0.00e+00` | 58.48% | 36.16% |
| `CLEAR-Eco` | 57.356% | 50.899% | 17.720 | 55.763% | 29.431% | 24.410 | `0.00e+00` | 58.40% | 47.40% |
| `Scan-S5clip` | 57.797% | 15.558% | 27.799 | 56.538% | 14.200% | 28.625 | `0.00e+00` | 58.76% | 15.13% |
| `Scan-S5zero` | 57.718% | 14.162% | 28.370 | 56.511% | 11.986% | 29.474 | `0.00e+00` | 58.75% | 14.04% |
| `Scan-S5zero-GR` | 57.776% | 14.162% | 28.370 | 56.549% | 11.986% | 29.474 | `0.00e+00` | 58.89% | 14.04% |

*(5-set columns are reference values from `stageC/summary_500.csv`; `Primary/P0` and `SwapS2/P0` columns were directly recomputed and matched bit-for-bit by `verify_clear_plus.py`.)*

### 3.2 Legacy & Dispatcher Regression

- **45/45 PASS**: elementwise equality for `route(x, S, "CLEAR")`, `route(x, S, "Rank-Balance")`, `route(x, S, "Balance scan")`, `monotone("Late scan", x, S)` vs `route(x, S, "Late scan lazy")`, default `route(x, S)` (remains `Rank-Balance` for `M=3`), and `route(x, S, m)` vs `ClearPlusRouter(x, m, sample_margin=None).run(S, b)` for all 8 unified methods.
- 500-draw `Primary/P0` reference check (all `|Δ| = 0.00e+00`): `CLEAR` `47.894%`, `Rank-Balance` `56.864%`, `Balance scan` `57.235%`, `Late scan lazy` `53.440%`.

### 3.3 Full Safety Suite (5 Locked Methods × 7 `(setting, task)` Pairs)

Tested on `Primary/P0` (all 5 tasks) and `SwapS2/P0` (`FinQA`, `AGNews`), with permutation invariance checked on `Primary/P0` (`FinQA`, `AGNews`) and `SwapS2/P0` (`FinQA`):

| Mode | Independent LOO | Label-Blindness | Masked-Replay Honesty | Permutation-Invariance |
| :--- | :---: | :---: | :---: | :---: |
| `WITH_MARGIN` (10 draws/task LOO) | `dom=0 / 283,150` (`bExc=0, p1Rev=0`) | `35/35` | `35/35` | `30/30` (`max=4.44e-16`) |
| `MARGIN_NONE` (1 draw/task LOO) | `dom=0 / 28,315` (`bExc=0, p1Rev=0`) | `35/35` | `35/35` | `30/30` (`max=4.44e-16`) |

## 4. Known Issue Kept Untouched: `DIR_SUFFIX_RE` Sign Bug in `src/scoring.py`

`src/scoring.py` is intentionally **not modified** so all historical caches (`results/crc_fixed/` and replay caches) remain 100% reproducible.

- **Bug location**: `src/scoring.py` lines 57–60 (`DIR_SUFFIX_RE`) and lines 87–89 (`number()`). Unlike `LEAD_NEG_RE` (lines 82–84), `number()` strips trailing negative direction suffixes (`decrease`, `loss`, `decline`, `drop`, `reduction`) when followed/preceded by `%` or `percent(age) (points)` without toggling the sign flag `neg` (e.g., `"5.2% decrease"` parses as `+0.052` instead of `-0.052`).
- **Scope on rebuilt FIN caches** (`results/formula_search/stageC/dir_fixed_cascades/`): **54 changed rows** across 9 FIN cascades — `FinQA`: 12 (`Primary/P0`), 8 (`SwapS1/P0`), 12 (`SwapS2/P0`), 4 (`Primary/P1`), 18 (`Primary/P2`); `FinanceBench`: **0** changed rows across all 4 settings. All 9 rebuilt caches pass `check_losses()`.
- **Blind sensitivity (`seed=2027, 500 draws`, 5-set Mean, `results/formula_search/stageC/dir_sensitivity.csv`)**:

| Method | `orig` Saved% | `dir_fixed` Saved% | `ΔSaved` | `orig` Tok% | `dir_fixed` Tok% | FIN LOO `dom` |
| :--- | ---: | ---: | ---: | ---: | ---: | :-: |
| `Scan-S5clip-GR` | 58.873% | 58.870% | `-0.002` | 14.917% | 14.970% | 0 |
| `CLEAR-Pro` | 58.687% | 58.684% | `-0.003` | 29.817% | 29.872% | 0 |
| `CLEAR-Pro-Bal` | 58.617% | 58.614% | `-0.003` | 34.176% | 34.230% | 0 |
| `CLEAR-Zero` | 58.484% | 58.474% | `-0.010` | 36.158% | 36.160% | 0 |
| `CLEAR-Eco` | 58.397% | 58.390% | `-0.007` | 47.401% | 47.415% | 0 |
| `Agree_scan` | 58.447% | 58.484% | `+0.037` | 14.045% | 14.064% | 0 |
| `CLEAR+T+obsA+e23(0.50b)` | 57.927% | 57.962% | `+0.034` | 28.935% | 28.937% | 0 |

All conclusions and safety invariants (`FIN LOO dom=0`) are invariant under fixing `DIR_SUFFIX_RE` (`|ΔSaved| ≤ 0.010 pp` for all 5 locked methods).
