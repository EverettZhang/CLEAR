"""Post-decision diagnostics. None of these numbers gates or changes a decision."""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds, minimize_scalar
from scipy.special import expit, logit
from scipy.sparse import csr_matrix
from src.core import Batch, budget
from src.scoring import CLASSES


def reference(w, result):
    """Independent replay on each V=S union {i}, vectorized by the winning policy.

    Replay all deferred audit rows under each query's own V balance. Insert i
    at its rank, not at the end. This function alone may read omitted labels.
    """
    grid, x, I, b = w.grid, w.x, w.I, w.b
    act = grid.actions(w.F[:, None], I)
    ok = (x.loss[I, act] <= (b-w.C[w.F])[:, None]).all(axis=2)
    winners = w.F[ok.argmax(axis=0)]
    ref = grid.actions(winners, I)
    spent = w.C[winners]+x.loss[I, ref]
    for k in np.unique(winners):
        cols = np.flatnonzero(winners == k)
        ids = I[cols]
        B = np.maximum(0, b-spent[cols]-w.reserve)
        initial = B.copy()
        waiting = ref[cols] == 0
        audit = w.S[grid.actions(k, w.S) == 0]
        for h in [*audit[np.argsort(w.rank[audit])], None]:
            insert = waiting if h is None else waiting & (w.rank[ids] < w.rank[h])
            if insert.any():
                take = insert & (B >= x.g[ids]).all(axis=1)
                ref[cols[take]] = w.q
                B[take] -= x.loss[ids[take], w.q]
                waiting = waiting & ~insert
            if h is not None:
                B[(B >= x.g[h]).all(axis=1)] -= x.loss[h, w.q]
        spent[cols] += initial-B
    dom = (x.loss[I, result.action[I]] > x.loss[I, ref]).any(axis=1)
    return dict(dom=int(dom.sum()), comparisons=len(I), within=int((spent <= b).all()),
                used=spent.mean(axis=0).tolist())


def reversals(grid):
    c = grid.counts(np.arange(grid.x.N))
    # Decreasing t1 or t2, finite axes only. Count each adjacent pair once.
    axes = tuple(slice(-2, None, -1) for _ in grid.shape)
    matrix = c[grid.position.reshape(grid.shape)[axes]]
    delta = grid.x.loss[:, 1].astype(int)-grid.x.loss[:, -1]
    i, j = np.triu_indices(len(c), 1)
    diff = c[i]-c[j]
    result = {"Inv. (%)": 100*((diff.min(axis=1) < 0) & (diff.max(axis=1) > 0)).mean()}
    # Rev.2 retains the paper's label for the last, monotone control.
    labels = ("1", "middle", "2") if grid.x.M == 3 else ("1", "2")
    for axis, label in enumerate(labels):
        change = np.diff(matrix, axis=axis)
        result["Rev."+label] = int((change < 0).any(axis=-1).sum())
        result["Pairs"+label] = int(np.prod(change.shape[:-1]))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        result["EAB"[a]+"↔"+"EAB"[b]] = 100*(delta[:, a]*delta[:, b] < 0).mean()
    return result


def attribution(x, orig, tight, joint, audit):
    if x.task not in CLASSES:
        return {}
    groups = {x.task: ~audit}
    if x.task == "AGNews":
        directional = np.isin(x.pred, ["Business", "Sports"])
        distinct = (x.pred != x.pred[:, :1]).any(axis=1)
        groups.update({"Biz↔Sport": distinct & directional.all(axis=1) & ~audit,
                       "Mixed": directional.any(axis=1) & ~directional.all(axis=1) & ~audit,
                       "World↔Sci": distinct & ~directional.any(axis=1) & ~audit})
    o, t, j = [d.action > 0 for d in (orig, tight, joint)]
    return {group: [int(v.sum()) for v in (mask, mask & ~o, mask & t & ~o,
            mask & j & ~t, mask & j & ~o)] for group, mask in groups.items()}


def oracle(x):
    """Maximize total releases with one route per row and all N labels known."""
    N, M = x.N, x.M
    idx = np.arange(N*M)
    one = csr_matrix((np.ones(N*M), (idx//M, idx)), shape=(N, N*M))
    loss = x.loss[:, 1:].reshape(N*M, -1).T
    fit = milp(-np.ones(N*M), integrality=1, bounds=Bounds(0, 1),
               constraints=[LinearConstraint(one, ub=1),
                            LinearConstraint(loss, ub=budget(N, pad=0))],
               options={"mip_rel_gap": 0.})
    if not fit.success:
        raise RuntimeError(fit.message)
    return round(-fit.fun)/N


def quality(x):
    result = {}
    for j in range(x.M):
        s = x.s[:, j]
        ok = 1-x.loss[:, j+1, 0]
        bins = np.minimum(9, (10*s).astype(int))
        ece = np.abs(np.bincount(bins, weights=s-ok)).sum()/x.N
        k = str(j+1)
        result.update({"A"+k: 100*ok.mean(), "E"+k: 100*ece, "B"+k: ((s-ok)**2).mean()})
    return result


def temperature(s, correct, target):
    def objective(log_t):
        z = logit(np.clip(s, 1e-7, 1-1e-7))*np.exp(-log_t)
        return np.mean(np.logaddexp(0, z)-correct*z)
    t = minimize_scalar(objective, bounds=(-5, 5), method="bounded").x
    return expit(logit(np.clip(target, 1e-7, 1-1e-7))*np.exp(-t))


def synthetic(kappa):
    rng = np.random.default_rng(2026)
    N, p1, p2 = 500, .22, .14
    a = rng.random(N) < p1
    p = kappa*p2/p1+(1-kappa)*p2
    b = rng.random(N) < np.where(a, p, (p2-p*p1)/(1-p1))
    g = np.column_stack((np.ones(N), rng.random(N) < .35, rng.random(N) < .25)).astype(np.int8)
    L = np.zeros((N, 3, 3), np.int8)
    L[:, 1] = a[:, None]*g
    L[:, 2] = b[:, None]*g
    L[:, 2, 1] ^= g[:, 1]*(rng.random(N) < .2)
    s = np.clip(.82-.45*L[:, 1:, 0]+rng.normal(0, .16, (N, 2)), 0, 1)
    e = (~a & ~b) | (a & b & (rng.random(N) < .15))
    # Independent loss classes; the simulated agreement is only a rank bonus.
    return Batch("Synthetic", s, g, L, e, np.tile([1, 2], (N, 1)), np.zeros((N, 2, 2), int),
                 np.full(N, None), np.arange(N))


def bootstrap(arrays, reps):
    """Each task contributes N_t × m item means. Reuse weights across m contrasts."""
    rng = np.random.default_rng(2026)
    draws = np.zeros((reps, arrays[0].shape[1]))
    for a in arrays:
        N = len(a)
        weights = rng.multinomial(N, np.full(N, 1/N), size=reps)
        draws += (weights @ a)/N/len(arrays)
    return draws


def significance(arrays, reps):
    sim = bootstrap(arrays, reps)*100
    mean = np.mean([a.mean(axis=0) for a in arrays], axis=0)*100
    p = np.minimum(1., 2*(np.minimum((sim <= 0).sum(axis=0),
                                     (sim >= 0).sum(axis=0))+1)/(reps+1))
    order = np.argsort(p, kind="stable")
    m = len(order)
    holm = np.zeros(m)
    holm[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(m, 0, -1)))
    rows = []
    for j in range(m):
        lo, hi = np.quantile(sim[:, j], [.025, .975])
        tail = .025/(m-int(np.flatnonzero(order == j)[0]))
        adjlo, adjhi = np.quantile(sim[:, j], [tail, 1-tail])
        rows.append(dict(delta=mean[j], low=lo, high=hi, p=p[j], Holm=holm[j],
                         step_low=adjlo, step_high=adjhi))
    return rows
