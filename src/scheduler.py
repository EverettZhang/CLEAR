"""CLEAR-Pro forecasts, ordering and stopping on the Local-first queue."""

import numpy as np

from .core import membership
from .local import admits


def projected_yields(router, S, local_result, rows, width=None):
    """Transfer audited late scenarios into each query's closing record."""
    x, g = router.x, router.grid
    _, prefix, groups = local_result.info["window"]
    d = np.full(x.N, -1)
    for k, (items, _, _) in enumerate(groups):
        d[items] = k
    d = d[rows]
    assert (d >= 0).all()
    # Neighbors supply late rank, eligibility, and observable agreement, never a gold label.
    dist = np.zeros((len(rows), len(S)))
    for z in router.features.T:
        dist += (z[rows, None] - z[S]) ** 2
    width = width or int(np.ceil(np.sqrt(len(S))))
    # Preserve audit order when equal distances straddle the last neighbor.
    donors = S[np.argsort(dist, axis=1, kind="stable")[:, :width]]
    p = np.zeros(len(rows))
    passes = router.gates
    _, late, local, rest = passes
    for k in np.unique(d):
        group = np.flatnonzero(d == k)
        i, j = rows[group], donors[group]
        _, pool, mid, end = local_result.info["records"][k]
        need = np.broadcast_to(x.g[i, None, :], (*j.shape, 3)).copy()
        if x.task in ("FinQA", "FinanceBench"):
            need[:, :, 1] = late["need"][j, 1]
        if x.task == "AGNews":
            need[:, :, 1] *= x.pred[j, -1] == "Sports"
            need[:, :, 2] *= x.pred[j, -1] == "Business"

        def allowed(ledger, gate):
            ranks, balance = ledger
            before = balance[np.searchsorted(ranks, gate["rank"][j])]
            return gate["elig"][j] & (before >= need).all(2)

        first = allowed(pool, late)
        retry = local["elig"][i] & admits(mid, local["rank"], i, local["need"])
        same = g.keys[j, x.M] == g.keys[j, x.M - 1]
        accept = (prefix[i, None] == 0) | same
        hits = np.where(first, accept, retry[:, None] | (allowed(end, rest) & accept))
        p[group] = hits.mean(1)
    return p


def price_order(tie, rows, cost, p):
    ratio = np.divide(cost, p, out=np.full_like(cost, np.inf), where=p > 0)
    return np.lexsort((tie[rows], ratio))


def queue(router, S, local_result):
    """Estimate prices from audited prompt lengths and yields from audited neighbors."""
    x = router.x
    rows = np.flatnonzero(local_result.called & ~membership(x.N, S))
    length = x.tok[:, -2, 0].astype(float)
    u = length[S]
    v = x.tok[S, -1, 0].astype(float)
    centered = u - u.mean()
    den = centered @ centered
    slope = (centered @ (v - v.mean())) / den if den else 0.0
    prompt = v.mean() + slope * (length[rows] - u.mean())
    cost = np.maximum(1.0, prompt) + x.tok[S, -1, 1].mean()
    contextual = projected_yields(router, S, local_result, rows)
    order = price_order(router.tie, rows, cost, contextual)
    return rows, contextual, cost, order


def static_keep(S, N, rows, p, cost, tie, retention=0.90):
    order = price_order(tie, rows, cost, p)
    k = np.searchsorted(np.cumsum(p[order]), retention * p.sum()) + 1 if p.any() else 0
    keep = membership(N, S)
    keep[rows[order[:k]]] = True
    return keep


def sequential_keep(S, N, rows, p, order, released, retention=0.90):
    """Request the next result only until observed yield covers forecast residual demand."""
    keep = membership(N, S)
    # suffix[k] is predicted releases after k observed calls.
    suffix = np.r_[np.cumsum(p[order][::-1])[::-1], 0.0]
    hits = 0
    for k, i in enumerate(rows[order]):
        if hits >= retention * (hits + suffix[k]):
            break
        keep[i] = True
        hits += int(released(i))
    return keep


def pro(router, S, local, retention=0.90):
    rows, p, _, order = queue(router, S, local)
    keep = sequential_keep(S, router.x.N, rows, p, order, lambda i: local.action[i] != 0, retention)
    return router.restrict(local, keep)
