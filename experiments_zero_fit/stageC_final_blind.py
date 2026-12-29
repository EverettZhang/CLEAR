"""Stage C (Wave 2b): Single-shot blind evaluation on seed=2027 (500 draws x 5 settings),
50-draw/task independent LOO, 2000-rep paired bootstrap CIs, and DIR_SUFFIX_RE sensitivity check.

Strict constraints:
- Reads locked recipes ONLY from results/formula_search/stageC/locked_recipes.json.
- Never modifies src/, artifacts/qa/, crc_fixed/, replay/, paper/, or prior scripts/reports.
- Writes ONLY stageC_final_blind.py and results/formula_search/stageC/*.
- Single-shot blind discipline: zero parameter tweaks after unsealing seed=2027.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
from typing import Any

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
CODE_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(CODE_DIR), str(CODE_DIR / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_utils import (  # noqa: E402
    CLEAN_CACHE,
    EXTRACTED_DIR,
    RESULTS_DIR,
    SETTINGS,
    BatchContext,
    _find_stage_files,
    _sample_cluster_metrics,
    ensure_extracted,
    load_sample_stats,
    load_setting,
    make_context,
    tasks_for_setting,
)
from src.baselines import monotone  # noqa: E402
from src.core import Batch, CAPS, Decision, budget, membership, priority, scan, tie_keys  # noqa: E402
from src.recovery import Router, admits, paired_ranks  # noqa: E402
import src.scoring as src_scoring  # noqa: E402
from src.scoring import CLASSES, FIN, SAMPLES, TASKS  # noqa: E402
from stageB_combos import SB_MAP, SBRunner, SBSpec  # noqa: E402
from stageB2_eco_check import Eco2Runner, Eco2Spec  # noqa: E402
from test_safety import flip_unaudited_labels, hide_context  # noqa: E402
from tools.cache import PAIRS, assemble, check_losses, from_parts, read as cache_read, safety_refusals, write as cache_write  # noqa: E402

OUT_DIR = RESULTS_DIR / "stageC"
CKPT_DIR = OUT_DIR / "ckpt"
DIR_FIXED_DIR = OUT_DIR / "dir_fixed_cascades"
LOCKED_PATH = OUT_DIR / "locked_recipes.json"

BLIND_SEED = 2027
BOOT_SEED = 2027999
DRAWS = 500
LOO_DRAWS = 50
DIR_LOO_DRAWS = 10
BOOT_REPS = 2000
WORKERS = 10

SETTING_NAMES = tuple(f"{p}/{pr}" for p, pr in SETTINGS)
SET4_NAMES = ("Primary/P0", "SwapS1/P0", "Primary/P1", "Primary/P2")
DROP_AG_TASKS = ("FinQA", "FinanceBench", "HotpotQA", "SST-2")

BASE_METHODS = (
    "Late(orig)",
    "Late(obsA)",
    "Agree_scan",
    "CLEAR(orig)",
    "CLEAR+T+obsA+e23(0.50b)",
    "Matched scan",
    "CompCRC",
    "ConfCascade",
    "Rank-Balance",
    "Balance scan",
)
CONTROL_METHODS = (
    "Scan_S5zero",
    "Scan_S5clip",
    "Scan_S5zero_GR",
)
MONOTONE_LAZY = ("Matched scan", "CompCRC", "ConfCascade")
DIR_BASE_REFS = (
    "Late(orig)",
    "Late(obsA)",
    "Agree_scan",
    "CLEAR+T+obsA+e23(0.50b)",
    "Scan_S5clip",
)


# ---------------------------------------------------------------------------
# Helpers: seed=2027 stream, locked recipe reconstruction, lazy monotone baselines
# ---------------------------------------------------------------------------

def blind_audits(N: int, n: int, draws: int, seed: int = BLIND_SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.permutation(N)[:n] for _ in range(draws)]


def load_locked_recipes() -> tuple[dict[str, Any], list[tuple[str, SBSpec | Eco2Spec, dict[str, Any]]]]:
    if not LOCKED_PATH.exists():
        raise FileNotFoundError(f"Missing locked recipes: {LOCKED_PATH}")
    locked = json.loads(LOCKED_PATH.read_text("utf-8"))
    assert locked.get("blind_seed_untouched") == BLIND_SEED, "Lock file blind seed mismatch"
    parsed: list[tuple[str, SBSpec | Eco2Spec, dict[str, Any]]] = []
    for entry in locked["recipes"]:
        d = entry["spec"]
        src = d.get("source")
        if src == "stageB_SBSpec":
            sp: SBSpec | Eco2Spec = SBSpec(
                name=d["name"],
                group=d["group"],
                kind=d["kind"],
                use_obsA_fin=bool(d["use_obsA_fin"]),
                use_obsAB_ag=bool(d["use_obsAB_ag"]),
                filter_invalid=bool(d["filter_invalid"]),
                order_kind=d["order_kind"],
                alpha=float(d["alpha"]),
                eta=float(d["eta"]),
                lam_pos=float(d["lam_pos"]),
                lam_neg=float(d["lam_neg"]),
                clip_neg_logit=bool(d["clip_neg_logit"]),
                margin_tie=bool(d["margin_tie"]),
                band_mode=d["band_mode"],
                grid_kind=d["grid_kind"],
                tight=bool(d["tight"]),
                skew_guard_z=(None if d["skew_guard_z"] is None else float(d["skew_guard_z"])),
                cap_global_mode=d["cap_global_mode"],
                gamma_E=(None if d["gamma_E"] is None else float(d["gamma_E"])),
                c_slack=float(d["c_slack"]),
                tP1=bool(d["tP1"]),
                shared_res=bool(d["shared_res"]),
                gr_passes=tuple(d["gr_passes"]),
                joint_mode=d["joint_mode"],
            )
        elif src == "stageB2_Eco2Spec":
            sp = Eco2Spec(
                name=d["name"],
                group=d["group"],
                grid_kind=d["grid_kind"],
                skew_guard_z=(None if d["skew_guard_z"] is None else float(d["skew_guard_z"])),
                cap_kind=d["cap_kind"],
                gamma_mode=d["gamma_mode"],
                gamma_val=float(d["gamma_val"]),
                c_slack=float(d["c_slack"]),
                tP1=bool(d["tP1"]),
                order_kind=d["order_kind"],
                eta=float(d["eta"]),
                lam_pos=float(d["lam_pos"]),
                lam_neg=float(d["lam_neg"]),
                clip_neg_logit=bool(d["clip_neg_logit"]),
                margin_tie=bool(d["margin_tie"]),
                gr_passes=tuple(d["gr_passes"]),
                joint_mode=d["joint_mode"],
                shared_res=bool(d["shared_res"]),
            )
        else:
            raise ValueError(f"Unknown locked spec source: {src}")
        parsed.append((entry["method"], sp, entry))
    return locked, parsed


class LazyMonotoneRunner:
    """Exact lazy-pruning wrappers for Matched scan, CompCRC, and ConfCascade.

    Verified against src.baselines.monotone(name, x, S).action on every draw.
    """

    def __init__(self, x: Batch, name: str):
        self.x = x
        self.name = name
        tie = tie_keys(x.N)
        top = -np.ones(x.N, dtype=np.float64)
        if name == "Matched scan":
            val = np.round(x.s[:, -1] + 0.05 * x.e, 12)
            self.rank_m, self.best_m = paired_ranks([(-val, -np.full(x.N, 1.05)), (tie, tie)])
        elif name in ("CompCRC", "ConfCascade"):
            self.rank_1 = np.argsort(priority(x, order="s1"))
            self.rank_m, self.best_m = paired_ranks([(-x.s[:, -1], top), (tie, tie)])
        else:
            raise ValueError(f"Unknown lazy monotone method: {name}")

    def run(self, S: np.ndarray, b: np.ndarray, *, verify_exact: bool = True) -> Decision:
        x = self.x
        audit = membership(x.N, S)
        I = np.flatnonzero(~audit)
        if self.name == "Matched scan":
            primary = scan(x, S, self.rank_m, b, x.M, need=x.g)
            possible = admits(primary, self.best_m, I, x.g)
            called = audit.copy()
            called[I[possible]] = True
            acc = possible & admits(primary, self.rank_m, I, x.g)
            action = np.zeros(x.N, dtype=np.int8)
            action[I[acc]] = x.M
            dec = Decision(action, called)
        else:
            if self.name == "CompCRC":
                half = budget(len(S), CAPS, ".5")
                cap1 = half
            else:
                cap1 = budget(len(S), CAPS, ".45")
            primary_1 = scan(x, S, self.rank_1, cap1, 1, need=x.g)
            adm_1 = admits(primary_1, self.rank_1, np.arange(x.N), x.g)
            spent_1 = cap1 - primary_1[1][-1]
            res_2 = budget(len(S), CAPS, ".5") if self.name == "CompCRC" else (b - spent_1)
            rem_S = S[~adm_1[S]]
            rem_I = np.flatnonzero((~audit) & (~adm_1))
            primary_2 = scan(x, rem_S, self.rank_m, res_2, x.M, need=x.g)
            poss_2 = admits(primary_2, self.best_m, rem_I, x.g) if len(rem_I) else np.zeros(0, dtype=bool)
            called = audit.copy()
            called[rem_I[poss_2]] = True
            acc_2 = poss_2 & admits(primary_2, self.rank_m, rem_I, x.g) if len(rem_I) else np.zeros(0, dtype=bool)
            action = np.zeros(x.N, dtype=np.int8)
            action[(~audit) & adm_1] = 1
            action[rem_I[acc_2]] = x.M
            p1_arr = np.where(audit, 0, adm_1.astype(np.int8))
            dec = Decision(
                action,
                called,
                p1=p1_arr,
                info={
                    "p1_skip_late": int((~audit & adm_1).sum()),
                    "opt_skip_late": int((~poss_2).sum()),
                },
            )
        if verify_exact:
            ref = monotone(self.name, x, S)
            assert np.array_equal(dec.action, ref.action), f"{self.name}/{x.task}: action mismatch vs monotone!"
        assert not ((dec.action == x.M) & (~dec.called)).any(), f"{self.name}: late action without call"
        assert dec.called[S].all(), f"{self.name}: skipped audited item"
        return dec


def _make_runner(ctx: BatchContext, sp: SBSpec | Eco2Spec, b: np.ndarray, cache: dict[str, Any] | None = None):
    if isinstance(sp, Eco2Spec):
        return Eco2Runner(ctx, sp, b, cache)
    return SBRunner(ctx, sp, b, cache)


def _all_method_specs(locked_recipes: list[tuple[str, SBSpec | Eco2Spec, dict[str, Any]]]) -> list[tuple[str, str, SBSpec | Eco2Spec | None]]:
    """Return ordered list of (name, group_label, spec_or_None)."""
    out: list[tuple[str, str, SBSpec | Eco2Spec | None]] = []
    for m in BASE_METHODS:
        if m in MONOTONE_LAZY:
            out.append((m, "G0_FairBase", None))
        else:
            out.append((m, "G0_Base", SB_MAP[m]))
    for m in CONTROL_METHODS:
        out.append((m, "G1_Control", SB_MAP[m]))
    for m, sp, _ in locked_recipes:
        out.append((m, "G_Locked", sp))
    return out


# ---------------------------------------------------------------------------
# DIR_SUFFIX_RE Negative-Sign Bug Monkeypatch & Isolated Rebuild
# ---------------------------------------------------------------------------

DIR_NEG_SUFFIX_RE = re.compile(r"\s+(?:decrease|loss|decline|drop|reduction)$", re.I)


def number_dir_fixed(value):
    """Fixed version of src.scoring.number that flips sign for negative direction suffixes."""
    s = str(value).strip().replace("−", "-")
    s_no_gloss = src_scoring.PAR_GLOSS_RE.sub("", s).strip()
    if s_no_gloss:
        s = s_no_gloss
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1].strip()
    s = src_scoring.CURR_PREFIX_RE.sub(r"\1", s)
    if src_scoring.LEAD_NEG_RE.match(s):
        neg = not neg
        s = src_scoring.LEAD_NEG_RE.sub("", s).strip()
    else:
        s = src_scoring.LEAD_VERB_RE.sub("", s).strip()
    s = src_scoring.CURR_PREFIX_RE.sub(r"\1", s)
    if DIR_NEG_SUFFIX_RE.search(s):
        s_no_neg = DIR_NEG_SUFFIX_RE.sub("", s).strip()
        inner = s_no_neg
        wrapped = inner.startswith("(") and inner.endswith(")")
        if wrapped:
            inner = inner[1:-1].strip()
        inner = src_scoring.CURR_PREFIX_RE.sub(r"\1", inner)
        already_neg = neg or inner.startswith("-")
        if not already_neg:
            neg = True
        s = inner if wrapped else s_no_neg
    else:
        s_dir = src_scoring.DIR_SUFFIX_RE.sub("", s).strip()
        if s_dir.endswith("%") or re.search(r"\s+percent(?:age)?(?:\s+points?)?$", s_dir, re.I):
            s = s_dir
    pct = s.endswith("%")
    if pct:
        s = s[:-1].strip()
    else:
        pct_word = re.search(r"\s+percent(?:age)?(?:\s+points?)?$", s, re.I)
        if pct_word:
            pct = True
            s = s[:pct_word.start()].strip()
        else:
            s = re.sub(r"\s*:\s*1$", "", s).strip()
            s = src_scoring.UNIT_SUFFIX_RE.sub("", s).strip()
            s = re.sub(r"(?<=\d)\s*[x×]$", "", s, flags=re.I).strip()
    if len(s) > 128 or not re.fullmatch(
            r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?", s):
        return None
    x = Decimal(s.replace(",", ""))
    sign, digits, exp = x.as_tuple()
    return Decimal((sign ^ neg, digits, exp - 2 * pct))


def _unit_test_dir_fixed() -> None:
    cases = [
        ("5.2% decrease", Decimal("-0.052")),
        ("-5.2% decrease", Decimal("-0.052")),
        ("(-5.2%) decrease", Decimal("-0.052")),
        ("(5.2%) decrease", Decimal("-0.052")),
        ("(5.2% decrease)", Decimal("-0.052")),
        ("$10 million decline", Decimal("-10")),
        ("-$10 million decline", Decimal("-10")),
        ("10 percentage point decrease", Decimal("-0.10")),
        ("16.35% reduction", Decimal("-0.1635")),
        ("32.1 billion dollars decrease", Decimal("-32.1")),
        ("$13,636 thousand decrease", Decimal("-13636")),
        ("5.2% increase", Decimal("0.052")),
        ("a decrease of 5.2%", Decimal("-0.052")),
        ("($10 million) decline", Decimal("-10")),
    ]
    for txt, exp in cases:
        got = number_dir_fixed(txt)
        assert got == exp, f"number_dir_fixed({txt!r}) = {got!r}, expected {exp!r}"


def _build_in_memory_sample_stats(task: str, pair: str, prompt: str, ids: np.ndarray) -> dict[str, np.ndarray]:
    """Compute A4 sample stats in memory using currently active src.scoring.canonical."""
    l1_dir = EXTRACTED_DIR / "data" / "l1_cache"
    roles = PAIRS[pair]
    M = len(roles)
    target_ids = ids.astype(str)
    N = len(target_ids)
    norm_ent = np.zeros((N, M), dtype=np.float64)
    margin = np.zeros((N, M), dtype=np.float64)
    sample_fail = np.full((N, M), SAMPLES, dtype=np.int8)
    valid_5 = np.zeros((N, M), dtype=bool)
    refused = np.zeros((N, M), dtype=bool)

    for j, role in enumerate(roles):
        parts_path, fail_path = _find_stage_files(l1_dir, task, role, prompt)
        refused_ids: set[str] = set()
        if fail_path is not None:
            with fail_path.open("r", encoding="utf-8") as f:
                refused_ids = safety_refusals(task, (json.loads(line) for line in f))
        last: dict[tuple[str, int], dict] = {}
        with parts_path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                last[(rec["id"], rec["part"])] = rec["response"]
        for i, uid in enumerate(target_ids):
            if uid in refused_ids and (uid, 0) not in last:
                refused[i, j] = True
                continue
            calls = [last[(uid, k)] for k in range(1, SAMPLES + 1)]
            ne, mg, fc = _sample_cluster_metrics(task, calls)
            norm_ent[i, j] = ne
            margin[i, j] = mg
            sample_fail[i, j] = fc
            valid_5[i, j] = True
    return {
        "ids": target_ids,
        "norm_ent": norm_ent,
        "margin": margin,
        "sample_fail": sample_fail,
        "valid_5": valid_5,
        "refused": refused,
    }


def rebuild_dir_fixed_cascades() -> dict[str, Any]:
    """Rebuild all FinQA & FinanceBench cascades with number_dir_fixed; copy all other files verbatim."""
    _unit_test_dir_fixed()
    DIR_FIXED_DIR.mkdir(parents=True, exist_ok=True)
    # Copy metadata & non-FIN cascade files verbatim
    copied_files = 0
    for src_f in CLEAN_CACHE.iterdir():
        if src_f.is_file():
            is_fin = src_f.name.startswith("FinQA__") or src_f.name.startswith("FinanceBench__")
            if not is_fin:
                shutil.copy2(src_f, DIR_FIXED_DIR / src_f.name)
                copied_files += 1

    l1_dir = EXTRACTED_DIR / "data" / "l1_cache"
    l0_dir = EXTRACTED_DIR / "data" / "l0_datasets"
    orig_number = src_scoring.number

    # Step A: Sanity check — unpatched rebuild matches CLEAN_CACHE bit-for-bit on FinQA/Primary/P0 and FinanceBench/Primary/P0
    def _assemble_task_setting(task: str, pair: str, prompt: str) -> list[dict]:
        rows = cache_read(l0_dir / f"{task}.jsonl")
        stages = []
        for role in PAIRS[pair]:
            parts_p, fail_p = _find_stage_files(l1_dir, task, role, prompt)
            parts = cache_read(parts_p)
            refused = safety_refusals(task, cache_read(fail_p)) if fail_p is not None else ()
            stages.append(from_parts(task, role, rows, parts, refused=refused))
        return assemble(task, rows, *stages)

    for task in FIN:
        rebuilt_orig = _assemble_task_setting(task, "Primary", "P0")
        clean_orig = cache_read(CLEAN_CACHE / f"{task}__Primary__P0.jsonl")
        assert len(rebuilt_orig) == len(clean_orig), f"Row count mismatch on {task}"
        diffs = 0
        for a, b_row in zip(rebuilt_orig, clean_orig, strict=True):
            if a != b_row:
                diffs += 1
        assert diffs == 0, f"Unpatched rebuild mismatch vs crc_fixed on {task}/Primary/P0: {diffs} rows!"

    # Step B: Patched rebuild for ALL 5 FinQA + ALL 4 FinanceBench cascades
    cascade_reports = []
    sample_diffs = []
    try:
        src_scoring.number = number_dir_fixed
        for pair, prompt in SETTINGS:
            for task in tasks_for_setting(prompt):
                if task not in FIN:
                    continue
                fname = f"{task}__{pair}__{prompt}.jsonl"
                clean_rows = cache_read(CLEAN_CACHE / fname)
                rebuilt = _assemble_task_setting(task, pair, prompt)
                check_losses(task, rebuilt)
                cache_write(DIR_FIXED_DIR / fname, rebuilt)

                clean_by_id = {r["id"]: r for r in clean_rows}
                changed_rows = 0
                field_counts: dict[str, int] = {}
                for r in rebuilt:
                    c = clean_by_id[r["id"]]
                    row_changed = False
                    for k in r:
                        if r[k] != c[k]:
                            field_counts[k] = field_counts.get(k, 0) + 1
                            row_changed = True
                            if len(sample_diffs) < 25 and (k.startswith("E") or k.startswith("score") or k == "equiv"):
                                sample_diffs.append({
                                    "cascade": fname,
                                    "id": r["id"],
                                    "field": k,
                                    "orig": c[k],
                                    "fixed": r[k],
                                    "y_true": r["y_true"],
                                    "pred": r.get(f"pred_{k[-1]}", r.get("pred_1", "")) if k != "equiv" else f"{r['pred_1']} || {r[f'pred_{len(PAIRS[pair])}']}",
                                })
                    if row_changed:
                        changed_rows += 1
                cascade_reports.append({
                    "cascade": fname,
                    "task": task,
                    "setting": f"{pair}/{prompt}",
                    "N": len(rebuilt),
                    "check_losses_pass": True,
                    "changed_rows": changed_rows,
                    "field_diffs": field_counts,
                })
    finally:
        src_scoring.number = orig_number

    return {
        "copied_non_fin_and_meta_files": copied_files,
        "unpatched_parity_check": "PASS (0 diffs on FinQA/Primary/P0 & FinanceBench/Primary/P0)",
        "cascades": cascade_reports,
        "sample_diffs": sample_diffs,
        "total_changed_rows": int(sum(c["changed_rows"] for c in cascade_reports)),
    }


# ---------------------------------------------------------------------------
# Parallel workers
# ---------------------------------------------------------------------------

def _load_ctx_from_cache(cache_dir: Path, pair: str, prompt: str, task: str, *, recompute_stats: bool = False) -> BatchContext:
    batches, _, costs = load_setting(cache_dir, pair, prompt)
    x = batches[task]
    if recompute_stats:
        st = _build_in_memory_sample_stats(task, pair, prompt, ids=x.ids)
    else:
        st = load_sample_stats(EXTRACTED_DIR, task, pair, prompt, ids=x.ids)
    return make_context(x, pair, prompt, st, costs[task])


def _eval_main_job(args: tuple, *, context=None) -> dict:
    ckpt_str, pair, prompt, task, draws, loo_draws, locked_entries = args
    ckpt_path = Path(ckpt_str)
    npz_path = ckpt_path.with_suffix(".npz")
    locked_names = [e["method"] for e in locked_entries]
    if context is None and ckpt_path.exists() and npz_path.exists():
        meta = json.loads(ckpt_path.read_text("utf-8"))
        if (
            meta.get("seed") == BLIND_SEED
            and meta.get("draws") == draws
            and meta.get("loo_draws") == loo_draws
            and meta.get("locked_names") == locked_names
        ):
            meta["from_ckpt"] = True
            return meta

    t0 = time.perf_counter()
    # Reconstruct specs locally in worker
    locked_parsed: list[tuple[str, SBSpec | Eco2Spec, dict[str, Any]]] = []
    for entry in locked_entries:
        d = entry["spec"]
        if d["source"] == "stageB_SBSpec":
            sp: SBSpec | Eco2Spec = SBSpec(
                name=d["name"], group=d["group"], kind=d["kind"],
                use_obsA_fin=bool(d["use_obsA_fin"]), use_obsAB_ag=bool(d["use_obsAB_ag"]),
                filter_invalid=bool(d["filter_invalid"]), order_kind=d["order_kind"],
                alpha=float(d["alpha"]), eta=float(d["eta"]),
                lam_pos=float(d["lam_pos"]), lam_neg=float(d["lam_neg"]),
                clip_neg_logit=bool(d["clip_neg_logit"]), margin_tie=bool(d["margin_tie"]),
                band_mode=d["band_mode"], grid_kind=d["grid_kind"], tight=bool(d["tight"]),
                skew_guard_z=(None if d["skew_guard_z"] is None else float(d["skew_guard_z"])),
                cap_global_mode=d["cap_global_mode"],
                gamma_E=(None if d["gamma_E"] is None else float(d["gamma_E"])),
                c_slack=float(d["c_slack"]), tP1=bool(d["tP1"]),
                shared_res=bool(d["shared_res"]), gr_passes=tuple(d["gr_passes"]),
                joint_mode=d["joint_mode"],
            )
        else:
            sp = Eco2Spec(
                name=d["name"], group=d["group"], grid_kind=d["grid_kind"],
                skew_guard_z=(None if d["skew_guard_z"] is None else float(d["skew_guard_z"])),
                cap_kind=d["cap_kind"], gamma_mode=d["gamma_mode"],
                gamma_val=float(d["gamma_val"]), c_slack=float(d["c_slack"]),
                tP1=bool(d["tP1"]), order_kind=d["order_kind"], eta=float(d["eta"]),
                lam_pos=float(d["lam_pos"]), lam_neg=float(d["lam_neg"]),
                clip_neg_logit=bool(d["clip_neg_logit"]), margin_tie=bool(d["margin_tie"]),
                gr_passes=tuple(d["gr_passes"]), joint_mode=d["joint_mode"],
                shared_res=bool(d["shared_res"]),
            )
        locked_parsed.append((entry["method"], sp, entry))

    all_cfgs = _all_method_specs(locked_parsed)
    loo_targets = set(locked_names) | {
        "CLEAR(orig)", "CLEAR+T+obsA+e23(0.50b)", "Scan_S5clip", "Scan_S5zero_GR", "Rank-Balance"
    }

    ctx = context if context is not None else _load_ctx_from_cache(CLEAN_CACHE, pair, prompt, task, recompute_stats=False)
    x = ctx.x
    main_tok = ctx.main_tok
    usd_item = ctx.usd_per_item
    tok_total = float(main_tok.sum())
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)

    audit_list = blind_audits(x.N, n, draws, seed=BLIND_SEED)
    shared_cache: dict[str, Any] = {}
    runners = []
    for name, grp, sp in all_cfgs:
        if sp is None:
            runners.append((name, grp, None, LazyMonotoneRunner(x, name)))
        else:
            r = _make_runner(ctx, sp, b, shared_cache)
            if isinstance(r, SBRunner) and r.skip_reason is not None:
                continue
            runners.append((name, grp, sp, r))

    # Precompute grid counts once per distinct grid object
    grid_obj_map: dict[int, Any] = {}
    for _, _, sp, r in runners:
        if sp is not None and getattr(r, "grid", None) is not None:
            grid_obj_map[id(r.grid)] = r.grid
    C_by_grid = {gid: [g.counts(S) for S in audit_list] for gid, g in grid_obj_map.items()}

    rows = []
    series_arrays: dict[str, np.ndarray] = {}
    loo_errors: list[str] = []

    for name, grp, sp, r in runners:
        ts = time.perf_counter()
        saved = np.empty(draws, dtype=np.float64)
        calls = np.empty(draws, dtype=np.float64)
        tok = np.empty(draws, dtype=np.float64)
        usd = np.empty(draws, dtype=np.float64)
        E = np.empty(draws, dtype=np.float64)
        A = np.empty(draws, dtype=np.float64)
        B = np.empty(draws, dtype=np.float64)
        over = np.empty(draws, dtype=np.float64)
        p1_saved = np.empty(draws, dtype=np.float64)
        p1_conf = np.empty(draws, dtype=np.float64)
        p2_rec = np.empty(draws, dtype=np.float64)
        p3_rec = np.empty(draws, dtype=np.float64)
        j_rec = np.empty(draws, dtype=np.float64)
        p1_skip_late = np.empty(draws, dtype=np.float64)
        opt_skip_late = np.empty(draws, dtype=np.float64)

        dom = loo_total = budget_exceed = p1_revised = 0
        do_loo = name in loo_targets
        is_sb_clear = (sp is not None) and (getattr(r, "grid", None) is not None)
        c_list = C_by_grid[id(r.grid)] if is_sb_clear else None

        for draw, S in enumerate(audit_list):
            if sp is None:
                dec = r.run(S, b, verify_exact=True)
                p1_skip_late[draw] = float(dec.info.get("p1_skip_late", 0))
                opt_skip_late[draw] = float(dec.info.get("opt_skip_late", 0))
            else:
                use_C = c_list[draw] if c_list is not None else None
                dec = r.run(S, b, counts=use_C)
                p1_skip_late[draw] = 0.0
                opt_skip_late[draw] = 0.0
            act = dec.action
            risk = x.loss[np.arange(x.N), act].sum(axis=0) / float(x.N - n)
            saved[draw] = 100.0 * (act > 0).mean()
            calls[draw] = 100.0 * dec.called.mean()
            tok[draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_total
            usd[draw] = float(usd_item[dec.called].sum()) / float(x.N)
            E[draw] = 100.0 * risk[0]
            A[draw] = 100.0 * risk[1]
            B[draw] = 100.0 * risk[2]
            over[draw] = 100.0 * float((risk > caps + 1e-12).any())
            p1_saved[draw] = 100.0 * (dec.p1 > 0).mean() if dec.p1 is not None else 0.0
            p1_conf[draw] = 100.0 * float(dec.info.get("conflicts", 0)) / float(x.N - n)
            p2_rec[draw] = float(dec.info.get("p2_rec", 0))
            p3_rec[draw] = float(dec.info.get("p3_rec", 0))
            j_rec[draw] = float(dec.info.get("joint_rec", 0))

            if do_loo and draw < loo_draws:
                v = r.verify(S, b, dec, counts=use_C, draw_idx=draw)
                dom += v["dom"]
                loo_total += v["total"]
                budget_exceed += v["budget_exceed"]
                p1_revised += v["p1_revised"]
                if (v["dom"] or v["budget_exceed"] or v["p1_revised"]) and len(loo_errors) < 10:
                    loo_errors.append(f"{pair}/{prompt}/{task}/{name}/d{draw}: {v}")

        # Pack per-draw (4, draws): [saved, tok, usd_1k, over]
        series_arrays[name] = np.vstack([saved, tok, usd, over]).astype(np.float64)

        rows.append({
            "setting": f"{pair}/{prompt}",
            "task": task,
            "N": x.N,
            "n": n,
            "M": x.M,
            "method": name,
            "group": grp,
            "draws": draws,
            "saved": float(saved.mean()),
            "saved_sd": float(saved.std(ddof=1)),
            "calls": float(calls.mean()),
            "tok": float(tok.mean()),
            "usd_1k": float(usd.mean()),
            "E": float(E.mean()),
            "A": float(A.mean()),
            "B": float(B.mean()),
            "E_se": float(E.std(ddof=1) / np.sqrt(draws)),
            "A_se": float(A.std(ddof=1) / np.sqrt(draws)),
            "B_se": float(B.std(ddof=1) / np.sqrt(draws)),
            "over": float(over.mean()),
            "p1_saved": float(p1_saved.mean()),
            "p1_conf": float(p1_conf.mean()),
            "p2_rec": float(p2_rec.mean()),
            "p3_rec": float(p3_rec.mean()),
            "joint_rec": float(j_rec.mean()),
            "p1_skip_late_avg": float(p1_skip_late.mean()),
            "opt_skip_late_avg": float(opt_skip_late.mean()),
            "loo_checked": bool(do_loo),
            "loo_draws": int(loo_draws if do_loo else 0),
            "loo_dom": int(dom),
            "loo_total": int(loo_total),
            "budget_exceed": int(budget_exceed),
            "p1_revised": int(p1_revised),
            "ms_per_draw": float(1000.0 * (time.perf_counter() - ts) / float(draws)),
        })

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **series_arrays)
    meta = {
        "label": f"{pair}/{prompt}/{task}",
        "seed": BLIND_SEED,
        "draws": draws,
        "loo_draws": loo_draws,
        "locked_names": locked_names,
        "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
        "loo_errors": loo_errors,
        "npz_path": str(npz_path),
        "from_ckpt": False,
    }
    ckpt_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def _eval_dir_fixed_fin_job(args: tuple) -> dict:
    """Re-run seed=2027 (500 draws + 10 LOO) on a rebuilt FIN cascade with number_dir_fixed active."""
    pair, prompt, task, draws, loo_draws, locked_entries = args
    t0 = time.perf_counter()
    orig_number = src_scoring.number
    try:
        src_scoring.number = number_dir_fixed
        ctx = _load_ctx_from_cache(DIR_FIXED_DIR, pair, prompt, task, recompute_stats=True)
        x = ctx.x
        main_tok = ctx.main_tok
        usd_item = ctx.usd_per_item
        tok_total = float(main_tok.sum())
        n = TASKS[task][1]
        b = budget(n)
        caps = np.asarray(CAPS)

        targets: list[tuple[str, SBSpec | Eco2Spec]] = [(m, SB_MAP[m]) for m in DIR_BASE_REFS]
        for entry in locked_entries:
            d = entry["spec"]
            if d["source"] == "stageB_SBSpec":
                sp: SBSpec | Eco2Spec = SBSpec(
                    name=d["name"], group=d["group"], kind=d["kind"],
                    use_obsA_fin=bool(d["use_obsA_fin"]), use_obsAB_ag=bool(d["use_obsAB_ag"]),
                    filter_invalid=bool(d["filter_invalid"]), order_kind=d["order_kind"],
                    alpha=float(d["alpha"]), eta=float(d["eta"]),
                    lam_pos=float(d["lam_pos"]), lam_neg=float(d["lam_neg"]),
                    clip_neg_logit=bool(d["clip_neg_logit"]), margin_tie=bool(d["margin_tie"]),
                    band_mode=d["band_mode"], grid_kind=d["grid_kind"], tight=bool(d["tight"]),
                    skew_guard_z=(None if d["skew_guard_z"] is None else float(d["skew_guard_z"])),
                    cap_global_mode=d["cap_global_mode"],
                    gamma_E=(None if d["gamma_E"] is None else float(d["gamma_E"])),
                    c_slack=float(d["c_slack"]), tP1=bool(d["tP1"]),
                    shared_res=bool(d["shared_res"]), gr_passes=tuple(d["gr_passes"]),
                    joint_mode=d["joint_mode"],
                )
            else:
                sp = Eco2Spec(
                    name=d["name"], group=d["group"], grid_kind=d["grid_kind"],
                    skew_guard_z=(None if d["skew_guard_z"] is None else float(d["skew_guard_z"])),
                    cap_kind=d["cap_kind"], gamma_mode=d["gamma_mode"],
                    gamma_val=float(d["gamma_val"]), c_slack=float(d["c_slack"]),
                    tP1=bool(d["tP1"]), order_kind=d["order_kind"], eta=float(d["eta"]),
                    lam_pos=float(d["lam_pos"]), lam_neg=float(d["lam_neg"]),
                    clip_neg_logit=bool(d["clip_neg_logit"]), margin_tie=bool(d["margin_tie"]),
                    gr_passes=tuple(d["gr_passes"]), joint_mode=d["joint_mode"],
                    shared_res=bool(d["shared_res"]),
                )
            targets.append((entry["method"], sp))

        audit_list = blind_audits(x.N, n, draws, seed=BLIND_SEED)
        shared_cache: dict[str, Any] = {}
        runners = [(m, _make_runner(ctx, sp, b, shared_cache)) for m, sp in targets]
        grid_obj_map = {id(r.grid): r.grid for _, r in runners if getattr(r, "grid", None) is not None}
        C_by_grid = {gid: [g.counts(S) for S in audit_list] for gid, g in grid_obj_map.items()}

        rows = []
        loo_errors: list[str] = []
        for m, r in runners:
            saved = np.empty(draws, dtype=np.float64)
            tok = np.empty(draws, dtype=np.float64)
            usd = np.empty(draws, dtype=np.float64)
            E = np.empty(draws, dtype=np.float64)
            A = np.empty(draws, dtype=np.float64)
            B = np.empty(draws, dtype=np.float64)
            over = np.empty(draws, dtype=np.float64)
            dom = loo_total = budget_exceed = p1_revised = 0
            c_list = C_by_grid[id(r.grid)] if getattr(r, "grid", None) is not None else None
            for draw, S in enumerate(audit_list):
                use_C = c_list[draw] if c_list is not None else None
                dec = r.run(S, b, counts=use_C)
                act = dec.action
                risk = x.loss[np.arange(x.N), act].sum(axis=0) / float(x.N - n)
                saved[draw] = 100.0 * (act > 0).mean()
                tok[draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_total
                usd[draw] = float(usd_item[dec.called].sum()) / float(x.N)
                E[draw] = 100.0 * risk[0]
                A[draw] = 100.0 * risk[1]
                B[draw] = 100.0 * risk[2]
                over[draw] = 100.0 * float((risk > caps + 1e-12).any())
                if draw < loo_draws:
                    v = r.verify(S, b, dec, counts=use_C, draw_idx=draw)
                    dom += v["dom"]
                    loo_total += v["total"]
                    budget_exceed += v["budget_exceed"]
                    p1_revised += v["p1_revised"]
                    if (v["dom"] or v["budget_exceed"] or v["p1_revised"]) and len(loo_errors) < 10:
                        loo_errors.append(f"DIR/{pair}/{prompt}/{task}/{m}/d{draw}: {v}")
            rows.append({
                "setting": f"{pair}/{prompt}",
                "task": task,
                "method": m,
                "saved": float(saved.mean()),
                "tok": float(tok.mean()),
                "usd_1k": float(usd.mean()),
                "E": float(E.mean()),
                "A": float(A.mean()),
                "B": float(B.mean()),
                "over": float(over.mean()),
                "loo_dom": int(dom),
                "loo_total": int(loo_total),
                "budget_exceed": int(budget_exceed),
                "p1_revised": int(p1_revised),
            })
        return {
            "label": f"DIR/{pair}/{prompt}/{task}",
            "elapsed_s": time.perf_counter() - t0,
            "rows": rows,
            "loo_errors": loo_errors,
        }
    finally:
        src_scoring.number = orig_number


# ---------------------------------------------------------------------------
# Safety audits on seed=2027 (locked recipes + LB/MR for lazy baselines)
# ---------------------------------------------------------------------------

def run_blind_safety_audits(
    locked_recipes: list[tuple[str, SBSpec | Eco2Spec, dict[str, Any]]],
    by_task: list[dict],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    contexts: dict[tuple[str, str], BatchContext] = {}
    for pair in ("Primary", "SwapS2"):
        batches, _, costs = load_setting(CLEAN_CACHE, pair, "P0")
        for task, x in batches.items():
            st = load_sample_stats(EXTRACTED_DIR, task, pair, "P0", ids=x.ids)
            contexts[(f"{pair}/P0", task)] = make_context(x, pair, "P0", st, costs[task])

    # LOO summary
    loo_rows = [r for r in by_task if r["loo_checked"]]
    per_method_loo: dict[str, dict[str, Any]] = {}
    for m in sorted({r["method"] for r in loo_rows}):
        grp = [r for r in loo_rows if r["method"] == m]
        per_method_loo[m] = {
            "settings": len({r["setting"] for r in grp}),
            "loo_dom": int(sum(r["loo_dom"] for r in grp)),
            "loo_total": int(sum(r["loo_total"] for r in grp)),
            "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
            "p1_revised": int(sum(r["p1_revised"] for r in grp)),
        }

    # LB on seed=2027 first draw per task (Primary/P0 & SwapS2/P0)
    lb_pass = lb_fail = 0
    lb_errors: list[str] = []
    for (st, task), ctx in contexts.items():
        n = TASKS[task][1]
        S = np.random.default_rng(BLIND_SEED).permutation(ctx.x.N)[:n]
        b = budget(n)
        audit = membership(ctx.x.N, S)
        flipped = flip_unaudited_labels(ctx, audit)
        ca: dict[str, Any] = {}
        cb: dict[str, Any] = {}
        for name, sp, _ in locked_recipes:
            try:
                ra = _make_runner(ctx, sp, b, ca)
                rb = _make_runner(flipped, sp, b, cb)
                da = ra.run(S, b)
                db = rb.run(S, b)
                ok = (
                    np.array_equal(da.action, db.action)
                    and np.array_equal(da.called, db.called)
                    and np.array_equal(ra.rank, rb.rank)
                )
                lb_pass += int(ok)
                lb_fail += int(not ok)
                if not ok:
                    lb_errors.append(f"LB FAIL {st}/{task}/{name}")
            except Exception as exc:
                lb_fail += 1
                lb_errors.append(f"LB EXC {st}/{task}/{name}: {exc}")

    # MR on seed=2027 first draw per task (all 5 Primary/P0 + FinQA/AGNews SwapS2/P0)
    mr_keys = [
        ("Primary/P0", "FinQA"),
        ("Primary/P0", "FinanceBench"),
        ("Primary/P0", "HotpotQA"),
        ("Primary/P0", "SST-2"),
        ("Primary/P0", "AGNews"),
        ("SwapS2/P0", "FinQA"),
        ("SwapS2/P0", "AGNews"),
    ]
    mr_pass = mr_fail = 0
    mr_errors: list[str] = []
    for key in mr_keys:
        ctx = contexts[key]
        n = TASKS[key[1]][1]
        S = np.random.default_rng(BLIND_SEED).permutation(ctx.x.N)[:n]
        b = budget(n)
        audit = membership(ctx.x.N, S)
        ctx_audit = hide_context(ctx, audit, audit)
        cf: dict[str, Any] = {}
        cp: dict[str, Any] = {}
        for name, sp, _ in locked_recipes:
            try:
                rf = _make_runner(ctx, sp, b, cf)
                full = rf.run(S, b)
                rp = _make_runner(ctx_audit, sp, b, cp)
                plan = rp.run(S, b).called
                ctx_blind = hide_context(ctx, audit, plan)
                rb = _make_runner(ctx_blind, sp, b)
                blind = rb.run(S, b)
                ok = (
                    np.array_equal(plan, full.called)
                    and np.array_equal(plan, blind.called)
                    and np.array_equal(blind.action, full.action)
                )
                mr_pass += int(ok)
                mr_fail += int(not ok)
                if not ok:
                    mr_errors.append(f"MR FAIL {key}/{name}")
            except Exception as exc:
                mr_fail += 1
                mr_errors.append(f"MR EXC {key}/{name}: {exc}\n{traceback.format_exc(limit=2)}")
        # Also verify MR honesty for the 3 lazy monotone baselines!
        for name in MONOTONE_LAZY:
            try:
                rf_m = LazyMonotoneRunner(ctx.x, name)
                full_m = rf_m.run(S, b, verify_exact=True)
                rp_m = LazyMonotoneRunner(ctx_audit.x, name)
                plan_m = rp_m.run(S, b, verify_exact=False).called
                ctx_blind_m = hide_context(ctx, audit, plan_m)
                rb_m = LazyMonotoneRunner(ctx_blind_m.x, name)
                blind_m = rb_m.run(S, b, verify_exact=False)
                ok = (
                    np.array_equal(plan_m, full_m.called)
                    and np.array_equal(plan_m, blind_m.called)
                    and np.array_equal(blind_m.action, full_m.action)
                )
                mr_pass += int(ok)
                mr_fail += int(not ok)
                if not ok:
                    mr_errors.append(f"MR FAIL {key}/{name}")
            except Exception as exc:
                mr_fail += 1
                mr_errors.append(f"MR EXC {key}/{name}: {exc}")

    loo_dom_tot = int(sum(d["loo_dom"] for d in per_method_loo.values()))
    loo_chk_tot = int(sum(d["loo_total"] for d in per_method_loo.values()))
    bud_tot = int(sum(d["budget_exceed"] for d in per_method_loo.values()))
    p1r_tot = int(sum(d["p1_revised"] for d in per_method_loo.values()))
    return {
        "seed": BLIND_SEED,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "loo": {
            "total_checks": loo_chk_tot,
            "dom": loo_dom_tot,
            "budget_exceed": bud_tot,
            "p1_revised": p1r_tot,
            "per_method": per_method_loo,
            "pass": (loo_dom_tot == 0 and bud_tot == 0 and p1r_tot == 0),
        },
        "label_blindness": {
            "pass_count": lb_pass,
            "fail_count": lb_fail,
            "errors": lb_errors[:30],
            "pass": lb_fail == 0,
        },
        "masked_replay": {
            "pass_count": mr_pass,
            "fail_count": mr_fail,
            "errors": mr_errors[:30],
            "pass": mr_fail == 0,
        },
        "all_passed": (
            loo_dom_tot == 0
            and bud_tot == 0
            and p1r_tot == 0
            and lb_fail == 0
            and mr_fail == 0
        ),
    }


# ---------------------------------------------------------------------------
# Paired 95% Bootstrap CI (2000 reps, rng=2027999)
# ---------------------------------------------------------------------------

def compute_paired_bootstrap(
    series_map: dict[tuple[str, str, str], np.ndarray],
    locked_names: list[str],
) -> list[dict[str, Any]]:
    """series_map[(setting, task, method)] has shape (4, 500): [saved, tok, usd_1k, over]."""
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, DRAWS, size=(BOOT_REPS, DRAWS))  # (2000, 500)

    # Precompute bootstrap mean per (setting, task, method): (4, 2000)
    boot_task: dict[tuple[str, str, str], np.ndarray] = {}
    point_task: dict[tuple[str, str, str], np.ndarray] = {}
    for key, arr in series_map.items():
        # arr: (4, 500) -> arr[:, idx] would be large if all at once, so chunk cleanly
        out = np.empty((4, BOOT_REPS), dtype=np.float64)
        for m_i in range(4):
            out[m_i] = arr[m_i, idx].mean(axis=1)
        boot_task[key] = out
        point_task[key] = arr.mean(axis=1)

    def _scope_vec(method: str, scope: str, use_boot: bool) -> np.ndarray | None:
        src = boot_task if use_boot else point_task
        if scope == "5-set":
            vals = []
            for pair, prompt in SETTINGS:
                st = f"{pair}/{prompt}"
                t_list = [src[(st, t, method)] for t in tasks_for_setting(prompt) if (st, t, method) in src]
                if len(t_list) != len(tasks_for_setting(prompt)):
                    return None
                vals.append(np.mean(t_list, axis=0))
            return np.mean(vals, axis=0)
        if scope == "Primary/P0":
            t_list = [src[("Primary/P0", t, method)] for t in tasks_for_setting("P0") if ("Primary/P0", t, method) in src]
            return np.mean(t_list, axis=0) if len(t_list) == 5 else None
        if scope == "SwapS2/P0":
            t_list = [src[("SwapS2/P0", t, method)] for t in tasks_for_setting("P0") if ("SwapS2/P0", t, method) in src]
            return np.mean(t_list, axis=0) if len(t_list) == 5 else None
        if scope == "4-set Drop-AGNews":
            per_task = []
            for t in DROP_AG_TASKS:
                s_list = [src[(st, t, method)] for st in SET4_NAMES if (st, t, method) in src]
                if not s_list:
                    return None
                per_task.append(np.mean(s_list, axis=0))
            return np.mean(per_task, axis=0)
        if scope == "5-set Drop-AGNews":
            per_task = []
            for t in DROP_AG_TASKS:
                s_list = [src[(st, t, method)] for st in SETTING_NAMES if (st, t, method) in src]
                expected_n = 4 if t == "FinanceBench" else 5
                if len(s_list) != expected_n:
                    return None
                per_task.append(np.mean(s_list, axis=0))
            return np.mean(per_task, axis=0)
        raise ValueError(f"Unknown scope: {scope}")

    refs = (
        "Late(orig)",
        "Late(obsA)",
        "Agree_scan",
        "CLEAR+T+obsA+e23(0.50b)",
        "Scan_S5clip",
        "Rank-Balance",
    )
    scopes = ("5-set", "Primary/P0", "SwapS2/P0", "4-set Drop-AGNews", "5-set Drop-AGNews")
    metric_names = ("dSaved", "dTok", "dUSD_1k", "dOver")

    # Cache scope vectors
    cache_b: dict[tuple[str, str], np.ndarray | None] = {}
    cache_p: dict[tuple[str, str], np.ndarray | None] = {}
    for m in (*locked_names, *refs):
        for sc in scopes:
            cache_b[(m, sc)] = _scope_vec(m, sc, True)
            cache_p[(m, sc)] = _scope_vec(m, sc, False)

    rows: list[dict[str, Any]] = []
    for m in locked_names:
        for ref in refs:
            for sc in scopes:
                bm, br = cache_b[(m, sc)], cache_b[(ref, sc)]
                pm, pr = cache_p[(m, sc)], cache_p[(ref, sc)]
                if bm is None or br is None:
                    continue
                diff_b = bm - br
                diff_p = pm - pr
                row: dict[str, Any] = {
                    "method": m,
                    "ref": ref,
                    "scope": sc,
                    "reps": BOOT_REPS,
                    "boot_seed": BOOT_SEED,
                }
                for mi, mn in enumerate(metric_names):
                    lo, hi = np.quantile(diff_b[mi], [0.025, 0.975])
                    row[f"{mn}_mean"] = float(diff_p[mi])
                    row[f"{mn}_boot_mean"] = float(diff_b[mi].mean())
                    row[f"{mn}_lo"] = float(lo)
                    row[f"{mn}_hi"] = float(hi)
                    row[f"{mn}_sig"] = "+" if lo > 0 else ("-" if hi < 0 else "ns")
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Aggregation, CSV & Markdown report writers
# ---------------------------------------------------------------------------

def _csv_write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(buf, keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8", newline="")


def _fmt(v: float, nd: int = 2, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{{:{'+' if signed else ''}.{nd}f}}".format(v)


def _aggregate_summary(by_task: list[dict], method_order: list[str]) -> tuple[list[dict], list[dict], list[dict]]:
    by_setting: list[dict] = []
    for pair, prompt in SETTINGS:
        st = f"{pair}/{prompt}"
        for m in method_order:
            grp = [r for r in by_task if r["setting"] == st and r["method"] == m]
            if not grp:
                continue
            w = np.array([r["N"] for r in grp], dtype=np.float64)
            sv = np.array([r["saved"] for r in grp], dtype=np.float64)
            by_setting.append({
                "setting": st,
                "method": m,
                "group": grp[0]["group"],
                "tasks": len(grp),
                "macro_saved": float(sv.mean()),
                "micro_saved": float(np.average(sv, weights=w)),
                "tok_pct": float(np.mean([r["tok"] for r in grp])),
                "usd_1k": float(np.mean([r["usd_1k"] for r in grp])),
                "calls_pct": float(np.mean([r["calls"] for r in grp])),
                "E": float(np.mean([r["E"] for r in grp])),
                "A": float(np.mean([r["A"] for r in grp])),
                "B": float(np.mean([r["B"] for r in grp])),
                "over_pct": float(np.mean([r["over"] for r in grp])),
                "p1_conf": float(np.mean([r["p1_conf"] for r in grp])),
                "p1_saved": float(np.mean([r["p1_saved"] for r in grp])),
                "p2_rec": float(np.sum([r["p2_rec"] for r in grp])),
                "p3_rec": float(np.sum([r["p3_rec"] for r in grp])),
                "joint_rec": float(np.sum([r["joint_rec"] for r in grp])),
                "loo_checked": grp[0]["loo_checked"],
                "loo_dom": int(sum(r["loo_dom"] for r in grp)),
                "loo_total": int(sum(r["loo_total"] for r in grp)),
                "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
                "p1_revised": int(sum(r["p1_revised"] for r in grp)),
            })

    sm = {(r["setting"], r["method"]): r for r in by_setting}
    agr_map = {r["setting"]: r for r in by_setting if r["method"] == "Agree_scan"}
    e23_map = {r["setting"]: r for r in by_setting if r["method"] == "CLEAR+T+obsA+e23(0.50b)"}
    sc_map = {r["setting"]: r for r in by_setting if r["method"] == "Scan_S5clip"}
    rb_map = {r["setting"]: r for r in by_setting if r["method"] == "Rank-Balance"}

    def _drop_ag(mname: str, st_set: tuple[str, ...]) -> tuple[float, float, float]:
        sv_t, tk_t, usd_t = [], [], []
        for t in DROP_AG_TASKS:
            rs = [r for r in by_task if r["method"] == mname and r["task"] == t and r["setting"] in st_set]
            if rs:
                sv_t.append(float(np.mean([r["saved"] for r in rs])))
                tk_t.append(float(np.mean([r["tok"] for r in rs])))
                usd_t.append(float(np.mean([r["usd_1k"] for r in rs])))
        return (float(np.mean(sv_t)), float(np.mean(tk_t)), float(np.mean(usd_t))) if sv_t else (float("nan"),) * 3

    drop4_e23 = _drop_ag("CLEAR+T+obsA+e23(0.50b)", SET4_NAMES)[0]
    drop4_rb = _drop_ag("Rank-Balance", SET4_NAMES)[0]
    drop4_agr = _drop_ag("Agree_scan", SET4_NAMES)[0]
    drop5_e23 = _drop_ag("CLEAR+T+obsA+e23(0.50b)", SETTING_NAMES)[0]
    drop5_agr = _drop_ag("Agree_scan", SETTING_NAMES)[0]

    summary: list[dict] = []
    drop_rows: list[dict] = []
    for m in method_order:
        grp = [sm[(st, m)] for st in SETTING_NAMES if (st, m) in sm]
        if not grp:
            continue
        grp4 = [sm[(st, m)] for st in SET4_NAMES if (st, m) in sm]
        p0 = sm.get(("Primary/P0", m))
        s1 = sm.get(("SwapS1/P0", m))
        s2 = sm.get(("SwapS2/P0", m))
        p1 = sm.get(("Primary/P1", m))
        p2 = sm.get(("Primary/P2", m))

        d4_sv, d4_tk, d4_u = _drop_ag(m, SET4_NAMES)
        d5_sv, d5_tk, d5_u = _drop_ag(m, SETTING_NAMES) if len(grp) == 5 else (float("nan"),) * 3

        summary.append({
            "method": m,
            "group": grp[0]["group"],
            "settings": len(grp),
            "mean_saved": float(np.mean([r["macro_saved"] for r in grp])),
            "mean_micro": float(np.mean([r["micro_saved"] for r in grp])),
            "mean4_saved": float(np.mean([r["macro_saved"] for r in grp4])),
            "mean4_tok": float(np.mean([r["tok_pct"] for r in grp4])),
            "P0": p0["macro_saved"] if p0 else float("nan"),
            "S1": s1["macro_saved"] if s1 else float("nan"),
            "S2": s2["macro_saved"] if s2 else float("nan"),
            "P1": p1["macro_saved"] if p1 else float("nan"),
            "P2": p2["macro_saved"] if p2 else float("nan"),
            "tok_pct": float(np.mean([r["tok_pct"] for r in grp])),
            "P0_tok": p0["tok_pct"] if p0 else float("nan"),
            "P0_usd": p0["usd_1k"] if p0 else float("nan"),
            "mean_usd": float(np.mean([r["usd_1k"] for r in grp])),
            "calls_pct": float(np.mean([r["calls_pct"] for r in grp])),
            "E": float(np.mean([r["E"] for r in grp])),
            "A": float(np.mean([r["A"] for r in grp])),
            "B": float(np.mean([r["B"] for r in grp])),
            "over_pct": float(np.mean([r["over_pct"] for r in grp])),
            "p1_conf": float(np.mean([r["p1_conf"] for r in grp])),
            "p1_saved": float(np.mean([r["p1_saved"] for r in grp])),
            "p3_rec": float(np.mean([r["p3_rec"] for r in grp])),
            "joint_rec": float(np.mean([r["joint_rec"] for r in grp])),
            "d_agr": float(np.mean([r["macro_saved"] - agr_map[r["setting"]]["macro_saved"] for r in grp])),
            "d_e23": float(np.mean([r["macro_saved"] - e23_map[r["setting"]]["macro_saved"] for r in grp])),
            "d_s5clip": float(np.mean([r["macro_saved"] - sc_map[r["setting"]]["macro_saved"] for r in grp])),
            "d_rb_4set": float(np.mean([r["macro_saved"] - rb_map[r["setting"]]["macro_saved"] for r in grp4])) if len(grp4) == 4 else float("nan"),
            "loo_checked": bool(grp[0]["loo_checked"]),
            "loo_dom": int(sum(r["loo_dom"] for r in grp)) if grp[0]["loo_checked"] else -1,
            "loo_total": int(sum(r["loo_total"] for r in grp)) if grp[0]["loo_checked"] else 0,
            "budget_exceed": int(sum(r["budget_exceed"] for r in grp)) if grp[0]["loo_checked"] else -1,
            "p1_revised": int(sum(r["p1_revised"] for r in grp)) if grp[0]["loo_checked"] else -1,
        })
        drop_rows.append({
            "method": m,
            "group": grp[0]["group"],
            "settings": len(grp),
            "drop_ag_4s_saved": d4_sv,
            "drop_ag_4s_tok": d4_tk,
            "drop_ag_4s_usd": d4_u,
            "d4_vs_agr": d4_sv - drop4_agr,
            "d4_vs_e23": d4_sv - drop4_e23,
            "d4_vs_rb": d4_sv - drop4_rb,
            "drop_ag_5s_saved": d5_sv,
            "drop_ag_5s_tok": d5_tk,
            "drop_ag_5s_usd": d5_u,
            "d5_vs_agr": d5_sv - drop5_agr if len(grp) == 5 else float("nan"),
            "d5_vs_e23": d5_sv - drop5_e23 if len(grp) == 5 else float("nan"),
        })
    return by_setting, summary, drop_rows


def _build_dir_sensitivity_rows(
    orig_by_task: list[dict],
    dir_rows: list[dict],
    methods: list[str],
) -> list[dict]:
    orig_map = {(r["setting"], r["task"], r["method"]): r for r in orig_by_task}
    dir_map = {(r["setting"], r["task"], r["method"]): r for r in dir_rows}
    out: list[dict] = []

    for m in methods:
        # 1. All 5-set mean (FIN rebuilt + non-FIN unchanged)
        for scope_label, task_filter in (
            ("5-set Mean (all 5 tasks)", None),
            ("FinQA (5 settings)", "FinQA"),
            ("FinanceBench (4 settings)", "FinanceBench"),
            ("Primary/P0 (all 5 tasks)", "P0_ALL"),
            ("SwapS2/P0 (all 5 tasks)", "S2_ALL"),
        ):
            def _collect(src_map: dict, is_dir: bool) -> dict[str, float]:
                sv_st, tk_st, u_st, E_st, A_st, B_st = [], [], [], [], [], []
                dom_s = 0
                if task_filter in ("FinQA", "FinanceBench"):
                    for pair, prompt in SETTINGS:
                        st = f"{pair}/{prompt}"
                        if task_filter not in tasks_for_setting(prompt):
                            continue
                        r = src_map[(st, task_filter, m)]
                        sv_st.append(r["saved"]); tk_st.append(r["tok"]); u_st.append(r["usd_1k"])
                        E_st.append(r["E"]); A_st.append(r["A"]); B_st.append(r["B"])
                        if is_dir:
                            dom_s += r["loo_dom"]
                elif task_filter in ("P0_ALL", "S2_ALL"):
                    st = "Primary/P0" if task_filter == "P0_ALL" else "SwapS2/P0"
                    for t in tasks_for_setting("P0"):
                        r = src_map[(st, t, m)] if (is_dir and t in FIN) else orig_map[(st, t, m)]
                        sv_st.append(r["saved"]); tk_st.append(r["tok"]); u_st.append(r["usd_1k"])
                        E_st.append(r["E"]); A_st.append(r["A"]); B_st.append(r["B"])
                        if is_dir and t in FIN:
                            dom_s += r["loo_dom"]
                else:
                    for pair, prompt in SETTINGS:
                        st = f"{pair}/{prompt}"
                        ts = tasks_for_setting(prompt)
                        rs = [src_map[(st, t, m)] if (is_dir and t in FIN) else orig_map[(st, t, m)] for t in ts]
                        sv_st.append(float(np.mean([r["saved"] for r in rs])))
                        tk_st.append(float(np.mean([r["tok"] for r in rs])))
                        u_st.append(float(np.mean([r["usd_1k"] for r in rs])))
                        E_st.append(float(np.mean([r["E"] for r in rs])))
                        A_st.append(float(np.mean([r["A"] for r in rs])))
                        B_st.append(float(np.mean([r["B"] for r in rs])))
                        if is_dir:
                            dom_s += sum(r["loo_dom"] for t, r in zip(ts, rs, strict=True) if t in FIN)
                return {
                    "saved": float(np.mean(sv_st)),
                    "tok": float(np.mean(tk_st)),
                    "usd_1k": float(np.mean(u_st)),
                    "E": float(np.mean(E_st)),
                    "A": float(np.mean(A_st)),
                    "B": float(np.mean(B_st)),
                    "loo_dom": int(dom_s),
                }

            om = _collect(orig_map, False)
            dm = _collect(dir_map, True)
            out.append({
                "scope": scope_label,
                "method": m,
                "orig_saved": om["saved"],
                "dir_saved": dm["saved"],
                "d_saved": dm["saved"] - om["saved"],
                "orig_tok": om["tok"],
                "dir_tok": dm["tok"],
                "d_tok": dm["tok"] - om["tok"],
                "orig_usd_1k": om["usd_1k"],
                "dir_usd_1k": dm["usd_1k"],
                "orig_E": om["E"],
                "dir_E": dm["E"],
                "orig_A": om["A"],
                "dir_A": dm["A"],
                "orig_B": om["B"],
                "dir_B": dm["B"],
                "dir_fin_loo_dom": dm["loo_dom"],
            })
    return out


def _write_report(
    *,
    total_elapsed: float,
    locked: dict[str, Any],
    b2_rows: list[dict],
    summary: list[dict],
    drop_rows: list[dict],
    ci_rows: list[dict],
    by_task: list[dict],
    safety: dict[str, Any],
    dir_rebuild: dict[str, Any],
    dir_sens: list[dict],
) -> None:
    locked_names = [e["method"] for e in locked["recipes"]]
    lines = [
        "# Stage C（Wave 2b）最终盲测报告：`seed=2027`（500 draws × 5 settings）与 `DIR_SUFFIX_RE` 敏感性复核",
        "",
        f"- **盲测纪律声明**：`stageC/locked_recipes.json` 于 **`{locked['locked_at_utc']}`** 严格基于 `seed=2026`（`draws=200`）锁定，`blind_seed_untouched=2027`；本报告对 `seed=2027` 执行**单次盲测**，锁定后零参数修改。",
        f"- 配置：`seed={BLIND_SEED}`, `draws={DRAWS} × 5 settings`（18 配方；`Rank-Balance`/`Balance scan` 为 3 阶段 4-set 参照），Bootstrap `2000 reps`（`rng={BOOT_SEED}`），`workers={WORKERS}`，总耗时 **`{total_elapsed:.1f}s`**。",
        "",
        "## 1. Stage B2 Eco2 精筛表（`seed=2026, 200 draws`）与锁定规则",
        "",
        f"- `Rank-Balance` 4-set 参照：`{locked['lock_rule']['rank_balance_mean4_ref']:.4f}`",
        f"- 触发锁定分支：**`{locked['lock_rule']['branch_triggered']}`**",
        f"- 合格 Eco 候选池（{len(locked['lock_rule']['eligible_eco_pool'])}）：`{locked['lock_rule']['eligible_eco_pool']}`",
        f"- Stage B2 安全审计：`LOO dom={locked['stageB2_safety_totals']['loo_dom']}/{locked['stageB2_safety_totals']['loo_total']:,}`，`LB={locked['stageB2_safety_totals']['lb_pass']}/70`，`MR={locked['stageB2_safety_totals']['mr_pass']}/49`，`PERM={locked['stageB2_safety_totals']['perm_pass']}/21`",
        "",
        "| Method | Source | Mean5 | Mean4 | Tok5% | P0Fin | S2 | ΔRB(4s) | dom | Gate |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: | :-: |",
    ]
    for r in b2_rows:
        lines.append(
            f"| {r['method']} | {r['source']} | {float(r['mean5_saved']):.2f} | {float(r['mean4_saved']):.2f} | "
            f"{float(r['tok_pct']):.2f} | {float(r['P0_fin_saved']):.2f} | {float(r['S2']):.2f} | "
            f"{float(r['d_rb_4set']):+.2f} | {r['loo_dom']} | {'Y' if r['passes_eco_gate'] == 'True' else 'N'} |"
        )

    lines += ["", "### 锁定最终配方（`locked_recipes.json`）", ""]
    for e in locked["recipes"]:
        lines.append(f"- Slot {e['slot']}（`{e['role']}`）：**`{e['method']}`**")

    # 2. Main seed=2027 table
    lines += [
        "",
        "## 2. `seed=2027`（500 draws × 5 settings）最终盲测主表",
        "",
        "| Method | Grp | nS | Mean | Micro | P0 | S1 | S2 | P1 | P2 | Tok% | P0Tok% | P0$/1k | Calls% | E | A | B | Over% | P1Conf% | P1Sav% | P3/J | dom |",
        "| :--- | :---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :-: |",
    ]
    for r in summary:
        dom_s = str(r["loo_dom"]) if r["loo_checked"] else "—"
        pj = f"{r['p3_rec']:.1f}/{r['joint_rec']:.1f}"
        lines.append(
            f"| {r['method']} | {r['group']} | {r['settings']} | "
            f"{_fmt(r['mean_saved'])} | {_fmt(r['mean_micro'])} | "
            f"{_fmt(r['P0'])} | {_fmt(r['S1'])} | {_fmt(r['S2'])} | {_fmt(r['P1'])} | {_fmt(r['P2'])} | "
            f"{_fmt(r['tok_pct'])} | {_fmt(r['P0_tok'])} | {_fmt(r['P0_usd'], 3)} | {_fmt(r['calls_pct'])} | "
            f"{_fmt(r['E'])} | {_fmt(r['A'])} | {_fmt(r['B'])} | {_fmt(r['over_pct'])} | "
            f"{_fmt(r['p1_conf'])} | {_fmt(r['p1_saved'])} | {pj} | {dom_s} |"
        )

    # Note on lazy monotone baselines
    mono_info = []
    for m in MONOTONE_LAZY:
        sub = [r for r in by_task if r["method"] == m]
        p1_sk = float(np.mean([r["p1_skip_late_avg"] for r in sub]))
        op_sk = float(np.mean([r["opt_skip_late_avg"] for r in sub]))
        mono_info.append(f"`{m}`: 平均每任务由 Phase-1 跳过晚调用 {p1_sk:.1f} 条、乐观拒绝跳过 {op_sk:.1f} 条")
    lines += [
        "",
        f"- 公平基线精确惰性剪枝核验：`Matched scan`、`CompCRC`、`ConfCascade` 在全部 24 × 500 = 12,000 次抽样上与 `src.baselines.monotone` 的 `action` **100% 逐元素一致**，并通过 Masked-Replay 诚实性校验（" + "；".join(mono_info) + "）。",
        "",
        "### 2.1 去掉 AGNews 后 4 任务均值（`FinQA / FinanceBench / HotpotQA / SST-2`）",
        "",
        "| Method | 4s DropAG | 4s Tok% | Δ vs Agr (4s) | Δ vs e23 (4s) | Δ vs RB (4s) | 5s DropAG | 5s Tok% | Δ vs Agr (5s) | Δ vs e23 (5s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    focus_drop = {"Late(obsA)", "Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance", "CompCRC", "ConfCascade", "Scan_S5clip", "Scan_S5zero_GR", *locked_names}
    for r in drop_rows:
        if r["method"] not in focus_drop:
            continue
        lines.append(
            f"| {r['method']} | {_fmt(r['drop_ag_4s_saved'])} | {_fmt(r['drop_ag_4s_tok'])} | "
            f"{_fmt(r['d4_vs_agr'], 2, True)} | {_fmt(r['d4_vs_e23'], 2, True)} | {_fmt(r['d4_vs_rb'], 2, True)} | "
            f"{_fmt(r['drop_ag_5s_saved'])} | {_fmt(r['drop_ag_5s_tok'])} | "
            f"{_fmt(r['d5_vs_agr'], 2, True)} | {_fmt(r['d5_vs_e23'], 2, True)} |"
        )

    # 3. Paired 95% Bootstrap CI
    lines += [
        "",
        "## 3. Paired 95% Bootstrap CI（`2000 reps`, `rng=2027999`）",
        "",
        "### 3.1 `5-set Mean`（ΔSaved% [95% CI] | ΔTok% | Δ$/1k | ΔOver%）",
        "",
        "| Locked Recipe | Ref | ΔSaved% [lo, hi] | Sig | ΔTok% [lo, hi] | Δ$/1k [lo, hi] | ΔOver% [lo, hi] |",
        "| :--- | :--- | :---: | :-: | :---: | :---: | :---: |",
    ]
    ci_map = {(r["method"], r["ref"], r["scope"]): r for r in ci_rows}
    for m in locked_names:
        for ref in ("Late(orig)", "Late(obsA)", "Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Scan_S5clip"):
            r = ci_map.get((m, ref, "5-set"))
            if not r:
                continue
            lines.append(
                f"| {m} | {ref} | {r['dSaved_mean']:+.2f} [{r['dSaved_lo']:+.2f}, {r['dSaved_hi']:+.2f}] | {r['dSaved_sig']} | "
                f"{r['dTok_mean']:+.2f} [{r['dTok_lo']:+.2f}, {r['dTok_hi']:+.2f}] | "
                f"{r['dUSD_1k_mean']:+.3f} [{r['dUSD_1k_lo']:+.3f}, {r['dUSD_1k_hi']:+.3f}] | "
                f"{r['dOver_mean']:+.2f} [{r['dOver_lo']:+.2f}, {r['dOver_hi']:+.2f}] |"
            )

    for sc_title, sc_key, sc_refs in (
        ("3.2 `Primary/P0`", "Primary/P0", ("Late(orig)", "Late(obsA)", "Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Scan_S5clip", "Rank-Balance")),
        ("3.3 `SwapS2/P0`", "SwapS2/P0", ("Late(orig)", "Late(obsA)", "Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Scan_S5clip")),
        ("3.4 `4-set Drop-AGNews`（excl. AGNews & SwapS2）", "4-set Drop-AGNews", ("Late(orig)", "Late(obsA)", "Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Scan_S5clip", "Rank-Balance")),
    ):
        lines += [
            "",
            f"### {sc_title}",
            "",
            "| Locked Recipe | Ref | ΔSaved% [lo, hi] | Sig | ΔTok% [lo, hi] | Δ$/1k [lo, hi] | ΔOver% [lo, hi] |",
            "| :--- | :--- | :---: | :-: | :---: | :---: | :---: |",
        ]
        for m in locked_names:
            for ref in sc_refs:
                r = ci_map.get((m, ref, sc_key))
                if not r:
                    continue
                lines.append(
                    f"| {m} | {ref} | {r['dSaved_mean']:+.2f} [{r['dSaved_lo']:+.2f}, {r['dSaved_hi']:+.2f}] | {r['dSaved_sig']} | "
                    f"{r['dTok_mean']:+.2f} [{r['dTok_lo']:+.2f}, {r['dTok_hi']:+.2f}] | "
                    f"{r['dUSD_1k_mean']:+.3f} [{r['dUSD_1k_lo']:+.3f}, {r['dUSD_1k_hi']:+.3f}] | "
                    f"{r['dOver_mean']:+.2f} [{r['dOver_lo']:+.2f}, {r['dOver_hi']:+.2f}] |"
                )

    # 4. Per-task Primary/P0 and SwapS2/P0 tables
    lines += [
        "",
        "## 4. `Primary/P0` 与 `SwapS2/P0` 逐任务最终明细（`Saved% / Tok%`）",
        "",
    ]
    detail_methods = ["Late(obsA)", "Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "CompCRC", "ConfCascade", "Rank-Balance", "Scan_S5clip", *locked_names]
    tm = {(r["setting"], r["task"], r["method"]): r for r in by_task}
    for st, idx_s in (("Primary/P0", "4.1"), ("SwapS2/P0", "4.2")):
        lines += [
            f"### {idx_s} `{st}`",
            "",
            "| Method | FinQA | FinanceBench | HotpotQA | SST-2 | AGNews | Mean |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | ---: |",
        ]
        for m in detail_methods:
            if (st, "FinQA", m) not in tm:
                continue
            cells = [f"{tm[(st, t, m)]['saved']:.2f}/{tm[(st, t, m)]['tok']:.1f}" for t in TASKS]
            mn = float(np.mean([tm[(st, t, m)]["saved"] for t in TASKS]))
            lines.append(f"| {m} | " + " | ".join(cells) + f" | {mn:.2f} |")
        lines.append("")

    # 5. DIR_SUFFIX_RE sensitivity check
    lines += [
        "## 5. `DIR_SUFFIX_RE` 负号 Bug 敏感性复核（隔离目录 `stageC/dir_fixed_cascades/`）",
        "",
        f"- 未打补丁重建一致性校验：**{dir_rebuild['unpatched_parity_check']}**",
        f"- 拷贝非 FIN 与元数据文件数：`{dir_rebuild['copied_non_fin_and_meta_files']}`",
        f"- 重建 FIN 缓存累计变动行数：**`{dir_rebuild['total_changed_rows']}`**（全部 9 个 FIN 缓存通过 `check_losses()`）",
        "",
        "### 5.1 FIN 缓存变动明细",
        "",
        "| Cascade | N | check_losses | Changed Rows | Field Diffs |",
        "| :--- | ---: | :-: | ---: | :--- |",
    ]
    for c in dir_rebuild["cascades"]:
        fd = ", ".join(f"{k}:{v}" for k, v in sorted(c["field_diffs"].items())) if c["field_diffs"] else "NONE"
        lines.append(f"| {c['cascade']} | {c['N']} | {'PASS' if c['check_losses_pass'] else 'FAIL'} | {c['changed_rows']} | {fd} |")

    lines += [
        "",
        "### 5.2 `orig` vs `dir_fixed` 盲测复核（`seed=2027, 500 draws`, FIN `10-draw LOO`）",
        "",
        "| Scope | Method | orig Saved% | dir_fixed Saved% | ΔSaved | orig Tok% | dir Tok% | orig $/1k | dir $/1k | orig E/A/B | dir E/A/B | FIN LOO dom |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :-: |",
    ]
    for r in dir_sens:
        if r["scope"] not in ("5-set Mean (all 5 tasks)", "FinQA (5 settings)", "FinanceBench (4 settings)"):
            continue
        lines.append(
            f"| {r['scope']} | {r['method']} | {r['orig_saved']:.2f} | {r['dir_saved']:.2f} | {r['d_saved']:+.2f} | "
            f"{r['orig_tok']:.2f} | {r['dir_tok']:.2f} | {r['orig_usd_1k']:.3f} | {r['dir_usd_1k']:.3f} | "
            f"{r['orig_E']:.2f}/{r['orig_A']:.2f}/{r['orig_B']:.2f} | {r['dir_E']:.2f}/{r['dir_A']:.2f}/{r['dir_B']:.2f} | {r['dir_fin_loo_dom']} |"
        )

    # 6. Safety & LOO summary
    lines += [
        "",
        "## 6. 安全与高强度 LOO 审计汇总（`seed=2027`）",
        "",
        f"- **独立增广审计 LOO（`50 draws/task × 5 settings`）**：总检查 **`{safety['loo']['total_checks']:,}`** 次，`dom={safety['loo']['dom']}`，`budget_exceed={safety['loo']['budget_exceed']}`，`p1_revised={safety['loo']['p1_revised']}` — **{'PASS' if safety['loo']['pass'] else 'FAIL'}**",
        f"- **Label-Blindness（锁定配方, `Primary/P0` & `SwapS2/P0` 全 5 任务）**：`PASS={safety['label_blindness']['pass_count']}` / `FAIL={safety['label_blindness']['fail_count']}` — **{'PASS' if safety['label_blindness']['pass'] else 'FAIL'}**",
        f"- **Masked-Replay Honesty（锁定配方 + 3 惰性基线, `Primary/P0` 全 5 + `SwapS2/P0` FinQA/AGNews）**：`PASS={safety['masked_replay']['pass_count']}` / `FAIL={safety['masked_replay']['fail_count']}` — **{'PASS' if safety['masked_replay']['pass'] else 'FAIL'}**",
        f"- **DIR_SUFFIX_RE FIN 重建 LOO（`10 draws/task` × 9 FIN 缓存）**：`dom={sum(r['dir_fin_loo_dom'] for r in dir_sens if r['scope'] in ('FinQA (5 settings)', 'FinanceBench (4 settings)'))}`",
        f"- 总耗时：**`{total_elapsed:.1f}s`**（安全审计 `{safety['elapsed_s']:.1f}s`）",
        "",
        "| Method | Settings | LOO Checks | dom | budget_exceed | p1_revised |",
        "| :--- | :-: | ---: | :-: | :-: | :-: |",
    ]
    for m, d in safety["loo"]["per_method"].items():
        lines.append(f"| {m} | {d['settings']} | {d['loo_total']:,} | {d['loo_dom']} | {d['budget_exceed']} | {d['p1_revised']} |")

    lines.append("")
    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_extracted()

    locked, locked_recipes = load_locked_recipes()
    locked_names = [e["method"] for e in locked["recipes"]]
    locked_entries = locked["recipes"]
    print(
        f"[StageC] Loaded {len(locked_names)} locked recipes from {LOCKED_PATH} "
        f"(locked_at_utc={locked['locked_at_utc']}): {locked_names}",
        flush=True,
    )

    jobs = [
        (str(CKPT_DIR / f"{pair}__{prompt}__{task}.json"), pair, prompt, task, DRAWS, LOO_DRAWS, locked_entries)
        for pair, prompt in SETTINGS
        for task in tasks_for_setting(prompt)
    ]
    print(
        f"[StageC] Launching {len(jobs)} jobs x {len(BASE_METHODS)+len(CONTROL_METHODS)+len(locked_names)} methods "
        f"x {DRAWS} draws (seed={BLIND_SEED}, LOO={LOO_DRAWS}, workers={WORKERS})...",
        flush=True,
    )

    by_task: list[dict] = []
    series_map: dict[tuple[str, str, str], np.ndarray] = {}
    loo_errors: list[str] = []
    t_eval = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_main_job, jobs):
            by_task.extend(res["rows"])
            loo_errors.extend(res["loo_errors"])
            label = res["label"]
            pair, prompt, task = label.split("/")
            st = f"{pair}/{prompt}"
            with np.load(res["npz_path"], allow_pickle=False) as data:
                for k in data.files:
                    series_map[(st, task, k)] = data[k]
            tag = "CKPT" if res.get("from_ckpt") else f"{res['elapsed_s']:.1f}s"
            print(f"  [DONE] {label:<28s} ({tag})", flush=True)
    print(f"[StageC] Main 500-draw evaluation done in {time.perf_counter() - t_eval:.1f}s", flush=True)
    if loo_errors:
        print(f"[WARN] Main LOO errors ({len(loo_errors)}): {loo_errors[:5]}", flush=True)

    # Safety audits on seed=2027
    safety = run_blind_safety_audits(locked_recipes, by_task)
    print(
        f"[StageC] Safety: ALL={safety['all_passed']} | "
        f"LOO dom={safety['loo']['dom']}/{safety['loo']['total_checks']:,} | "
        f"LB={safety['label_blindness']['pass_count']}/{safety['label_blindness']['pass_count']+safety['label_blindness']['fail_count']} | "
        f"MR={safety['masked_replay']['pass_count']}/{safety['masked_replay']['pass_count']+safety['masked_replay']['fail_count']}",
        flush=True,
    )

    # Aggregation & Drop-AGNews
    method_order = [*BASE_METHODS, *CONTROL_METHODS, *locked_names]
    _, summary, drop_rows = _aggregate_summary(by_task, method_order)

    # Paired 95% Bootstrap CI (2000 reps)
    t_boot = time.perf_counter()
    ci_rows = compute_paired_bootstrap(series_map, locked_names)
    print(f"[StageC] Paired 2000-rep bootstrap CIs computed in {time.perf_counter() - t_boot:.1f}s ({len(ci_rows)} rows)", flush=True)

    # Step 3: DIR_SUFFIX_RE sensitivity check in isolated dir
    t_dir = time.perf_counter()
    print("[StageC] Rebuilding isolated dir_fixed_cascades/ (FinQA + FinanceBench)...", flush=True)
    dir_rebuild = rebuild_dir_fixed_cascades()
    print(
        f"[StageC] dir_fixed rebuild done: changed_rows={dir_rebuild['total_changed_rows']}, "
        f"unpatched_parity={dir_rebuild['unpatched_parity_check']}",
        flush=True,
    )
    dir_jobs = [
        (pair, prompt, task, DRAWS, DIR_LOO_DRAWS, locked_entries)
        for pair, prompt in SETTINGS
        for task in tasks_for_setting(prompt)
        if task in FIN
    ]
    dir_rows: list[dict] = []
    dir_loo_errors: list[str] = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_dir_fixed_fin_job, dir_jobs):
            dir_rows.extend(res["rows"])
            dir_loo_errors.extend(res["loo_errors"])
            print(f"  [DONE] {res['label']:<32s} ({res['elapsed_s']:.1f}s)", flush=True)
    if dir_loo_errors:
        print(f"[WARN] DIR LOO errors ({len(dir_loo_errors)}): {dir_loo_errors[:5]}", flush=True)
    dir_methods = [*DIR_BASE_REFS, *locked_names]
    dir_sens = _build_dir_sensitivity_rows(by_task, dir_rows, dir_methods)
    print(f"[StageC] DIR_SUFFIX_RE sensitivity done in {time.perf_counter() - t_dir:.1f}s", flush=True)

    # Enrich safety_500.json with DIR_SUFFIX_RE rebuild & LOO details
    safety["dir_fixed_rebuild"] = dir_rebuild
    safety["dir_fixed_loo_dom"] = int(sum(r["loo_dom"] for r in dir_rows))
    safety["dir_fixed_loo_total"] = int(sum(r["loo_total"] for r in dir_rows))
    safety["dir_fixed_budget_exceed"] = int(sum(r["budget_exceed"] for r in dir_rows))
    safety["dir_fixed_p1_revised"] = int(sum(r["p1_revised"] for r in dir_rows))
    safety["all_passed"] = bool(
        safety["all_passed"]
        and safety["dir_fixed_loo_dom"] == 0
        and safety["dir_fixed_budget_exceed"] == 0
        and safety["dir_fixed_p1_revised"] == 0
    )

    # Write all outputs
    _csv_write(OUT_DIR / "summary_500.csv", summary)
    _csv_write(OUT_DIR / "by_task_500.csv", by_task)
    _csv_write(OUT_DIR / "ci_bootstrap.csv", ci_rows)
    _csv_write(OUT_DIR / "drop_agnews.csv", drop_rows)
    _csv_write(OUT_DIR / "dir_sensitivity.csv", dir_sens)
    (OUT_DIR / "safety_500.json").write_text(json.dumps(safety, indent=2, ensure_ascii=False), encoding="utf-8")

    b2_rows = list(csv.DictReader((OUT_DIR / "stageB2_summary.csv").open("r", encoding="utf-8")))
    total_elapsed = time.perf_counter() - t0
    _write_report(
        total_elapsed=total_elapsed,
        locked=locked,
        b2_rows=b2_rows,
        summary=summary,
        drop_rows=drop_rows,
        ci_rows=ci_rows,
        by_task=by_task,
        safety=safety,
        dir_rebuild=dir_rebuild,
        dir_sens=dir_sens,
    )

    print(f"\n[StageC] COMPLETE in {total_elapsed:.1f}s -> {OUT_DIR}", flush=True)
    print(f"  safety all_passed = {safety['all_passed']}", flush=True)
    return 0 if safety["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
