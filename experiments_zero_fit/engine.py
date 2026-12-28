"""Generalized zero-fit CLEAR and Order-Scan execution engine with LOO verifier."""
from __future__ import annotations

from itertools import product
import sys
from pathlib import Path
from typing import Callable

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.baselines import log_wealth  # noqa: E402
from src.core import Batch, CAPS, Decision, Grid, membership, scan  # noqa: E402
from src.recovery import admits, agreement, paired_ranks  # noqa: E402
from src.scoring import FIN, JOINT_TASKS, canonical  # noqa: E402


def compute_need(
    x: Batch,
    q: int,
    *,
    use_obsA_fin: bool = True,
    use_obsAB_ag: bool = False,
    filter_invalid: bool = False,
    canon_ban_fin: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (need, best_need, valid_mask) using ONLY observable signals.

    Never reads loss[:, :, 0], loss[:, :, 2], or gold.
    On FIN with use_obsA_fin, reads observable arithmetic trace loss[:, q, 1].
    On AGNews with use_obsAB_ag, reads pred[:, q-1] class strings.
    """
    need = x.g.copy()
    best_need = x.g.copy()
    if use_obsA_fin and x.task in FIN:
        need[:, 1] = x.loss[:, q, 1]
        best_need[:, 1] = 0
    if use_obsAB_ag and x.task == "AGNews":
        pred_q = x.pred[:, q - 1]
        need[:, 1] = x.g[:, 1] * np.array([p == "Sports" for p in pred_q], dtype=np.int8)
        need[:, 2] = x.g[:, 2] * np.array([p == "Business" for p in pred_q], dtype=np.int8)
        best_need[:, 1] = 0
        best_need[:, 2] = 0
    valid_mask = np.ones(x.N, dtype=bool)
    if filter_invalid:
        valid_mask &= np.array([str(p).strip() != "" for p in x.pred[:, q - 1]], dtype=bool)
    if canon_ban_fin and x.task in FIN:
        valid_mask &= np.array([canonical(x.task, p) is not None for p in x.pred[:, q - 1]], dtype=bool)
    return need, best_need, valid_mask


def pair_ranks(real_keys: list[np.ndarray], best_keys: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Wrap src.recovery.paired_ranks for arbitrary lexsort key tuples."""
    pairs = []
    for v, bv in zip(real_keys, best_keys, strict=True):
        if not np.all(np.isfinite(v)) or not np.all(np.isfinite(bv)):
            raise ValueError("Non-finite rank key encountered")
        pairs.append((v, bv))
    r, br = paired_ranks(pairs)
    return r, br


def scan_masked(
    x: Batch,
    S: np.ndarray,
    rank: np.ndarray,
    balance: np.ndarray,
    q: int,
    *,
    need: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Prefix ledger scan skipping inadmissible audited rows (0 debit)."""
    need = x.g if need is None else need
    if valid_mask is not None:
        S = S[valid_mask[S]]
    return scan(x, S, rank, balance, q, need=need)


def run_order_scan(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    rank: np.ndarray,
    need: np.ndarray,
    *,
    best_rank: np.ndarray | None = None,
    best_need: np.ndarray | None = None,
    requires_all_late: bool = False,
    valid_mask: np.ndarray | None = None,
) -> Decision:
    """Single-phase lazy Order-Scan with exact optimistic call pruning."""
    audit = membership(x.N, S)
    I = np.flatnonzero(~audit)
    called = np.ones(x.N, dtype=bool) if requires_all_late else audit.copy()
    primary = scan_masked(x, S, rank, b, x.M, need=need, valid_mask=valid_mask)
    if requires_all_late:
        possible = np.ones(len(I), dtype=bool)
    else:
        br = rank if best_rank is None else best_rank
        bn = need if best_need is None else best_need
        possible = admits(primary, br, I, bn)
        called[I[possible]] = True
    accepted = np.zeros(len(I), dtype=bool)
    acc_mask = admits(primary, rank, I[possible], need)
    if valid_mask is not None:
        acc_mask &= valid_mask[I[possible]]
    accepted[possible] = acc_mask
    action = np.zeros(x.N, dtype=np.int8)
    action[I[accepted]] = x.M
    return Decision(action, called)


class TokenCostGrid(Grid):
    """E1: Grid ordered by unlabeled batch mean per-stage total token cost.

    Reads x.tok[:, -1], so callers must mark requires_all_late=True.
    Uses c_j = mean_D(tok_in_j + tok_out_j) for j=0..M-1 and review penalty
    c_review = 10 * c_{M-1} (preserving the 10x review-cost ratio in Grid).
    """

    def __init__(self, x: Batch, sizes=None, equiv: str = "sound"):
        self.x = x
        sizes = sizes or ((13, 9, 9) if x.M == 3 else (16, 22))
        self.tracks = int(np.prod(sizes[:-1]))
        axes = []
        for j, m in enumerate(sizes):
            levels = np.linspace(0, 1, m - 1)
            axis = levels if j == x.M - 1 else np.unique(np.quantile(x.s[:, j], levels, method="linear"))
            axes.append(np.r_[axis, np.inf])
        self.shape = tuple(map(len, axes))
        cuts = np.array(list(product(*axes)))
        stage_tok = np.array(
            [max(1.0, float(x.tok[:, j].sum(axis=1).mean())) for j in range(x.M)],
            dtype=np.float64,
        )
        cost = (10.0 * stage_tok[-1]) * np.minimum(1.0, cuts[:, -1]) + stage_tok[-1]
        for j in reversed(range(x.M - 1)):
            below = np.searchsorted(np.sort(x.s[:, j]), cuts[:, j]) / x.N
            cost = stage_tok[j] + below * cost
        idx = np.lexsort((*cuts.T[::-1], np.round(cost, 12)))
        self.cuts = cuts[idx]
        self.t, self.u = self.cuts[:, 0], self.cuts[:, -1]
        self.position = np.argsort(idx).reshape(-1, self.shape[-1])
        self.keys = x.equivalence(equiv)
        self.tables = None


def _local_valid(x: Batch, j: int) -> np.ndarray:
    """Observable local output validity for 0-indexed stage j < M."""
    preds = x.pred[:, j]
    valid = np.array([str(p).strip() != "" for p in preds], dtype=bool)
    if x.task in FIN:
        valid &= np.array([canonical(x.task, p) is not None for p in preds], dtype=bool)
    return valid


class UniversalLocalGrid(Grid):
    """E2/E3: Zero-late-call LocalGrid unified for M=2 and M=3.

    Stage j < M-1 (0-indexed j in 0..M-2) is eligible iff:
      valid(i, j) == 1 & obsA(i, j) == 0 & (votes_early >= 2 or s_j == 1).
    For M=3: votes_early >= 2 means agreement between local stages 0 and 1.
    For M=2: only stage 0 is local, so eligibility reduces to valid & obsA==0 & s_0==1.
    """

    def __init__(self, x: Batch, mode: str, tie: np.ndarray):
        self.x = x
        self.keys = x.equivalence("sound")
        self.tables = None
        if mode not in ("consensus", "efficiency"):
            raise ValueError(f"Unknown UniversalLocalGrid mode: {mode}")
        if x.M == 3:
            agree01 = agreement(x, 0, 1).astype(bool)
            sizes = (13, 9)
        elif x.M == 2:
            agree01 = np.zeros(x.N, dtype=bool)
            sizes = (22,)
        else:
            raise ValueError(f"Unsupported M={x.M}")

        caps = np.asarray(CAPS, dtype=np.float64)
        c_risk = (x.g.astype(np.float64) / caps).sum(axis=1)
        tok_in0 = np.maximum(1.0, x.tok[:, 0, 0].astype(np.float64))

        exits = []
        for j, size in enumerate(sizes):
            eligible = _local_valid(x, j) & (agree01 | (x.s[:, j] == 1.0))
            if x.task in FIN:
                eligible &= x.loss[:, j + 1, 1] == 0
            if mode == "consensus":
                if x.M == 3:
                    order = np.lexsort((tie, -x.s[:, 1 - j], ~agree01, -x.s[:, j]))
                else:
                    order = np.lexsort((tie, -x.s[:, 0]))
            else:
                q_hat = (5.0 * x.s[:, j] + 0.5) / 6.0
                eff = tok_in0 * q_hat / (1.0 + c_risk)
                order = np.lexsort((tie, -eff))
            ids = order[eligible[order]]
            rank = np.full(x.N, x.N, dtype=np.int64)
            rank[ids] = np.arange(len(ids))
            cuts = np.unique(np.linspace(0, len(ids), size).round().astype(int))
            exits.append(rank < cuts[:, None])

        if x.M == 3:
            actions = np.where(exits[0][:, None], 1, 2 * exits[1][None, :]).reshape(-1, x.N)
            order = np.lexsort((-(actions == 1).sum(1), -(actions > 0).sum(1)))
        else:
            actions = exits[0].astype(np.int8)
            order = np.argsort(-(actions > 0).sum(1), kind="stable")
        self.table = actions[order].astype(np.int8)
        self.t = np.arange(len(order))
        self.u = np.full(len(order), np.inf)
        self.tracks = len(order)

    def actions(self, k, rows, x=None):
        return self.table[k, rows]


def log_wealth_stop_fn(caps: tuple[float, ...] = CAPS, delta: float = 0.05) -> Callable:
    """D5b dynamic stopping rule using src.baselines.log_wealth."""
    def _stop(grid: Grid, S: np.ndarray, b: np.ndarray, C: np.ndarray):
        x = grid.x
        n = len(S)
        # Match CascadeFilter K definition: budget(N, u, pad=0) + 1
        from src.core import budget
        K = budget(x.N, caps, pad=0) + 1
        tracks = max(1, grid.tracks)
        lw = log_wealth(grid.losses(S), x.N, K, tracks, delta)
        passed = (lw >= np.log(tracks / delta)).all(axis=1)
        F = np.flatnonzero(passed)
        full_idx = len(grid.t) - 1
        if len(F) == 0:
            F = np.array([full_idx], dtype=int)
        elif F[-1] != full_idx:
            F = np.r_[F, full_idx]
        slack = np.maximum(0, b - C[F])
        return F, slack

    return _stop


def _local_retry_setup(x: Batch, tie: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    agree01 = agreement(x, 0, 1).astype(bool)
    local_rank = np.argsort(np.lexsort((tie, ~agree01, -x.s[:, 1])))
    local_need = x.g.copy()
    if x.task in FIN:
        local_need[:, 1] = x.loss[:, 2, 1]
    return local_rank, local_need


def run_clear(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    grid: Grid,
    cap1: np.ndarray,
    rank: np.ndarray,
    need: np.ndarray,
    *,
    best_rank: np.ndarray | None = None,
    best_need: np.ndarray | None = None,
    requires_all_late: bool = False,
    valid_mask: np.ndarray | None = None,
    tight: bool = True,
    shared_res: bool = True,
    secondary_stage: str | None = None,
    conflict_reuse: bool = False,
    joint_stage2: bool = False,
    dynamic_stop_fn: Callable | None = None,
    maxima: np.ndarray | None = None,
    joint_tables: np.ndarray | None = None,
    local_rank: np.ndarray | None = None,
    local_need: np.ndarray | None = None,
    counts: np.ndarray | None = None,
) -> Decision:
    """Generalized two-pass CLEAR execution engine."""
    audit = membership(x.N, S)
    I = np.flatnonzero(~audit)
    C = grid.counts(S) if counts is None else counts
    cap1 = np.asarray(cap1, dtype=np.int64)
    if dynamic_stop_fn is not None:
        F, slack = dynamic_stop_fn(grid, S, b, C)
    else:
        F = np.flatnonzero((C <= cap1).all(axis=1))
        if len(F) == 0:
            raise ValueError(f"{x.task}: empty feasible Pass-1 set for cap1={cap1}")
        slack = cap1 - C[F]

    if tight and x.task in JOINT_TASKS:
        if maxima is None:
            jt = grid.joint_tables() if joint_tables is None else joint_tables
            maxima = jt.max(axis=0)
    else:
        maxima = None

    called = np.ones(x.N, dtype=bool) if requires_all_late else audit.copy()
    first = grid.keys[I, grid.actions(F[0], I)]
    agree = np.ones(len(I), dtype=bool)
    end = np.zeros(len(I), dtype=int)
    last = np.zeros(len(I), dtype=np.int8)
    pending = np.arange(len(I))

    for pos, k in enumerate(F):
        if not len(pending):
            break
        rows = I[pending]
        a = grid.actions(k, rows)
        need_p1 = x.g[rows] if maxima is None else maxima[rows, a]
        stop = (a == 0) | (need_p1 <= slack[pos]).all(axis=1)
        if not requires_all_late:
            called[rows] |= np.isfinite(grid.u[k]) & ((a == x.M) | (a == 0))
        conflict = (a != 0) & (grid.keys[rows, a] != first[pending])
        agree[pending[conflict]] = False
        stop |= conflict
        end[pending[stop]] = pos
        last[pending[stop]] = a[stop]
        pending = pending[~stop]

    d = F[end]
    p1 = np.zeros(x.N, dtype=np.int8)
    p1[I] = np.where(agree, last, 0)
    action = p1.copy()

    use_secondary = (
        x.M == 3
        and secondary_stage is not None
        and (secondary_stage == "all" or (secondary_stage == "fin" and x.task in FIN))
    )
    if use_secondary and (local_rank is None or local_need is None):
        raise ValueError("secondary_stage requires local_rank and local_need")

    if conflict_reuse:
        pool = p1[I] == 0
    else:
        pool = agree & (last == 0) & (p1[I] == 0)

    br = rank if best_rank is None else best_rank
    bn = need if best_need is None else best_need
    z = np.zeros(len(I), dtype=np.int8)
    pools: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    closers = np.unique(d[pool])

    for d_val in closers:
        group = np.flatnonzero(pool & (d == d_val))
        rows = I[group]
        deferred = S[grid.actions(d_val, S) == 0]
        residual = np.maximum(0, (b - C[d_val]) if shared_res else (b - cap1))
        primary = scan_masked(x, deferred, rank, residual, x.M, need=need, valid_mask=valid_mask)
        pools[int(d_val)] = primary

        if requires_all_late:
            possible = np.ones(len(rows), dtype=bool)
        else:
            possible = admits(primary, br, rows, bn)
            called[rows[possible]] = True

        accepted = np.zeros(len(rows), dtype=bool)
        acc_mask = admits(primary, rank, rows[possible], need)
        if valid_mask is not None:
            acc_mask &= valid_mask[rows[possible]]
        accepted[possible] = acc_mask

        empty = end[group] == 0
        if conflict_reuse:
            late_ok = np.where(agree[group], empty | (grid.keys[rows, x.M] == first[group]), True)
        else:
            late_ok = empty | (grid.keys[rows, x.M] == first[group])
        z[group[accepted]] = x.M
        action[rows[accepted & late_ok]] = x.M

        if use_secondary:
            rest = primary[1][-1]
            local_ok = empty | (grid.keys[rows, 2] == first[group])
            retry = ~accepted & local_ok
            if x.task in FIN:
                retry &= local_need[rows, 1] == 0
            if rest[0] > 0 and retry.any():
                rej_mask = ~admits(primary, rank, deferred, need)
                if valid_mask is not None:
                    rej_mask |= ~valid_mask[deferred]
                candidates = deferred[rej_mask]
                if x.task in FIN:
                    candidates = candidates[local_need[candidates, 1] == 0]
                secondary = scan(x, candidates, local_rank, rest, 2, need=local_need)
                ids = rows[retry]
                action[ids[admits(secondary, local_rank, ids, local_need)]] = 2

    if joint_stage2 and x.task in JOINT_TASKS:
        jt = grid.joint_tables() if joint_tables is None else joint_tables
        unresolved = action[I] == 0
        if unresolved.any():
            # Re-walk conflicting prefixes without conflict stopping (like Window.widths()).
            re_pending = np.flatnonzero(~agree)
            end_j = end.copy()
            last_j = last.copy()
            for pos, k in enumerate(F):
                if not len(re_pending):
                    break
                rows_r = I[re_pending]
                a_r = grid.actions(k, rows_r)
                need_r = x.g[rows_r] if maxima is None else maxima[rows_r, a_r]
                stop_r = (a_r == 0) | (need_r <= slack[pos]).all(axis=1)
                end_j[re_pending[stop_r]] = pos
                last_j[re_pending[stop_r]] = a_r[stop_r]
                re_pending = re_pending[~stop_r]
            d_j = F[end_j]
            scan_need = unresolved & (last_j == 0)
            z_j = z.copy()
            for d_val in np.unique(d_j[scan_need]):
                group = np.flatnonzero(scan_need & (d_j == d_val))
                rows = I[group]
                if int(d_val) not in pools:
                    deferred = S[grid.actions(d_val, S) == 0]
                    residual = np.maximum(0, (b - C[d_val]) if shared_res else (b - cap1))
                    pools[int(d_val)] = scan_masked(
                        x, deferred, rank, residual, x.M, need=need, valid_mask=valid_mask
                    )
                primary = pools[int(d_val)]
                acc = admits(primary, rank, rows, need)
                if valid_mask is not None:
                    acc &= valid_mask[rows]
                z_j[group[acc]] = x.M

            J = np.flatnonzero(unresolved)
            I_u = I[J]
            allowed = np.ones((len(J), x.M), dtype=bool)
            for table in jt:
                pend_j = np.arange(len(I_u))
                for pos, k in enumerate(F):
                    if not len(pend_j):
                        break
                    rows_u = I_u[pend_j]
                    a_u = grid.actions(k, rows_u)
                    win = (table[rows_u, a_u] <= slack[pos]).all(axis=1)
                    idx_w = pend_j[win]
                    z_eff = np.where(a_u[win] == 0, z_j[J[idx_w]], a_u[win])
                    allowed[idx_w] &= (
                        table[I_u[idx_w], 1:] <= table[I_u[idx_w], z_eff][:, None]
                    ).all(axis=2)
                    pend_j = pend_j[~win]
            action[I_u] = np.where(allowed.any(axis=1), allowed.argmax(axis=1) + 1, 0)
            called[I_u] = True

    return Decision(action, called, p1=p1, widths=end + 1, info={"closers": len(pools)})


def verify_loo(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    dec: Decision,
    *,
    grid: Grid | None = None,
    cap1: np.ndarray | None = None,
    rank: np.ndarray,
    need: np.ndarray,
    valid_mask: np.ndarray | None = None,
    shared_res: bool = True,
    secondary_stage: str | None = None,
    local_rank: np.ndarray | None = None,
    local_need: np.ndarray | None = None,
    dynamic_stop_fn: Callable | None = None,
    counts: np.ndarray | None = None,
    task_label: str | None = None,
    draw_idx: int | None = None,
) -> dict:
    """Independent vectorized augmented-audit LOO verification for every i in I."""
    audit = membership(x.N, S)
    assert not (dec.action[S] != 0).any(), "Admitted an audited item"
    assert dec.called[S].all(), "Skipped calling late model on audited item"
    assert not ((dec.action == x.M) & ~dec.called).any(), "Assigned late action without calling"
    p1_revised = 0
    if dec.p1 is not None:
        p1_revised = int(((dec.p1 != 0) & (dec.action != dec.p1)).any())

    I = np.flatnonzero(~audit)
    V = np.column_stack((np.broadcast_to(S, (len(I), len(S))), I))
    b = np.asarray(b, dtype=np.int64)

    if grid is None:
        a = np.zeros(V.shape, dtype=np.int8)
        balance = np.broadcast_to(b, (len(I), len(b))).copy()
    elif dynamic_stop_fn is not None:
        a = np.zeros(V.shape, dtype=np.int8)
        balance = np.empty((len(I), len(b)), dtype=np.int64)
        C_S = grid.counts(S) if counts is None else counts
        for idx, i_item in enumerate(I):
            V_i = V[idx]
            C_i = C_S + grid.losses(np.array([i_item])).sum(axis=1, dtype=np.int32)
            F_i, _ = dynamic_stop_fn(grid, V_i, b, C_i)
            k_i = F_i[0]
            a[idx] = grid.actions(k_i, V_i)
            cost_i = x.loss[V_i, a[idx]].sum(axis=0)
            balance[idx] = b - cost_i
    else:
        cap1_arr = np.asarray(cap1, dtype=np.int64)
        C_S = grid.counts(S) if counts is None else counts
        F = np.flatnonzero((C_S <= cap1_arr).all(axis=1))
        actions_I = grid.actions(F[:, None], I)
        fits = (C_S[F, None] + x.loss[I, actions_I] <= cap1_arr).all(axis=2)
        assert fits.any(axis=0).all(), "No feasible Pass-1 policy in augmented audit"
        k_star = F[fits.argmax(axis=0)]
        a = grid.actions(k_star[:, None], V)
        if shared_res:
            balance = b - x.loss[V, a].sum(axis=1)
        else:
            # Split-budget: deferred items always receive residual b - cap1 regardless of k*.
            balance = np.broadcast_to(np.maximum(0, b - cap1_arr), (len(I), len(b))).copy()

    budget_exceed = int((balance < 0).any())
    row = np.arange(len(I))
    for col in np.argsort(rank[V], axis=1).T:
        h = V[row, col]
        take = (a[row, col] == 0) & (balance >= need[h]).all(axis=1)
        if valid_mask is not None:
            take &= valid_mask[h]
        a[take, col[take]] = x.M
        balance[take] -= x.loss[h[take], x.M]

    use_secondary = (
        grid is not None
        and x.M == 3
        and secondary_stage is not None
        and (secondary_stage == "all" or (secondary_stage == "fin" and x.task in FIN))
    )
    if use_secondary:
        for col in np.argsort(local_rank[V], axis=1).T:
            h = V[row, col]
            take = (a[row, col] == 0) & (balance >= local_need[h]).all(axis=1)
            if x.task in FIN:
                take &= x.loss[h, 2, 1] == 0
            a[take, col[take]] = 2
            balance[take] -= x.loss[h[take], 2]

    budget_exceed += int((balance < 0).any())
    loss_dec = x.loss[I, dec.action[I]]
    loss_ref = x.loss[I, a[:, -1]]
    dom_mask = (loss_dec > loss_ref).any(axis=1)
    first_example = None
    if dom_mask.any():
        j = int(np.flatnonzero(dom_mask)[0])
        item_idx = int(I[j])
        first_example = {
            "task": task_label or x.task,
            "draw": draw_idx,
            "item_id": str(x.ids[item_idx]),
            "action": int(dec.action[item_idx]),
            "ref_action": int(a[j, -1]),
            "loss_action": loss_dec[j].tolist(),
            "loss_ref": loss_ref[j].tolist(),
        }
    return {
        "dom": int(dom_mask.sum()),
        "total": int(len(I)),
        "budget_exceed": budget_exceed,
        "p1_revised": p1_revised,
        "first_example": first_example,
    }
