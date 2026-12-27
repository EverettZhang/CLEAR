"""Comparators from Experimental Setup and full-batch level tests."""
from functools import lru_cache
import numpy as np
from scipy.stats import hypergeom
from .core import CAPS, Decision, budget, membership, priority, relay, tie_keys

ROUTERS = ("Late threshold", "FrugalGPT", "AutoMix", "RouteLLM")
MONO = ("Fixed prefix", "Late scan", "ConfCascade", "CompCRC", "Equal-split CRC")
GRIDS = ("Empirical grid", "Boot. CRC-C", "Exact LTT", "CascadeFilter", "Pareto Split")
SINGLE = ("Stage 1 only", "Stage 2 only", "Stage 3 only")
OURS = ("CLEAR-1", "CLEAR", "CLEAR-CB", "CLEAR-Q", "CLEAR+Joint")
METHODS = ROUTERS + MONO + GRIDS + SINGLE + OURS


def direct(x, S, a, called):
    action = np.broadcast_to(a, (x.N,)).astype(np.int8)
    action[S] = 0
    return Decision(action, np.broadcast_to(called, (x.N,)).astype(bool))


def logistic(features, y, target):
    if np.unique(y).size == 1:
        return np.full(len(target), y[0], float)
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(C=1., solver="lbfgs", max_iter=500)
    return model.fit(features, y).predict_proba(target)[:, 1]


def router(name, x, S, u=CAPS):
    audit = membership(x.N, S)
    # The adapted two-route comparators use the endpoints of the cascade.
    if name == "RouteLLM":
        f = np.column_stack((x.s[:, [0, -1]], x.g[:, 1:]))
        probs = np.stack([logistic(f[S], 1-x.loss[S, j, 0], f) for j in (1, x.M)])
        a = np.select([probs[0] >= .9, probs[1] >= .9], [1, x.M], 0)
        return direct(x, S, a, True)
    m = {"Late threshold": 40, "FrugalGPT": 16, "AutoMix": 14}[name]
    axis = np.linspace(0, 1, m)
    t1 = [np.inf] if name == "Late threshold" else axis
    early = x.s[:, 0] >= np.repeat(t1, m)[:, None]
    late = x.s[:, -1] >= np.tile(axis, len(t1))[:, None]
    if name == "AutoMix":
        late |= x.e.astype(bool)
    A = np.where(early, 1, np.where(late, x.M, 0))
    counts = x.loss[S, A[:, S]].sum(axis=1)
    valid = counts <= budget(len(S), u, pad=0)
    valid = valid[:, 0] if name == "FrugalGPT" else valid.all(axis=1)
    if not valid.any():
        return direct(x, S, 0, True)
    k = np.where(valid, (A[:, ~audit] != 0).sum(axis=1), -1).argmax()
    # Selection maximizes realized coverage across all candidate policies.
    return direct(x, S, A[k], (~early).any(axis=0) | audit)


def monotone(name, x, S, u=CAPS):
    b = budget(len(S), u)
    early, late = priority(x, order="s1"), priority(x, order="late")
    if name == "Fixed prefix":
        return relay(x, S, [(1, early, None, False)], b=b, prefix=True)
    if name == "Late scan":
        return relay(x, S, [(x.M, late, None, False)], b=b)
    if name == "Matched scan":
        return relay(x, S, [(x.M, priority(x), None, False)], b=b)
    half = budget(len(S), u, ".5")
    if name == "CompCRC":
        limits = (lambda _: half, lambda used: used + half)
    elif name == "Remainder to late":
        limits = (lambda _: half, lambda used: used + b-half)
    elif name == "ConfCascade":
        limits = (lambda _: budget(len(S), u, ".45"), None)
    else:
        raise ValueError(name)
    return relay(x, S, [(1, early, limits[0], False), (x.M, late, limits[1], False)], b=b)


def log_wealth(loss, N, K, tracks, delta=.05):
    """B.5, input shape (..., n, R), no peeking at the current observation."""
    n = loss.shape[-2]
    t = np.arange(1, n+1)[:, None]
    prev = loss.cumsum(axis=-2)-loss
    mu = np.maximum(0., (K-prev)/(N-t+1))
    error = (loss-(.5+prev)/t)**2
    var = (.25+error.cumsum(axis=-2)-error)/t
    bet = np.minimum(.5/np.maximum(1-mu, 1e-15),
                     np.sqrt(2*np.log(tracks/delta)/(n*var)))
    logm = np.log1p(bet*(mu-loss)).sum(axis=-2)
    impossible = ((mu > 1) | ((mu == 1) & (loss == 0))).any(axis=-2)
    return np.where(impossible | (K > N), np.inf, logm)


@lru_cache(maxsize=2048)
def critical(N, n, K, level):
    if K <= 0:
        return -1
    if K > N:
        return n
    # Invert the discrete CDF; include equality at the boundary.
    k = int(hypergeom.ppf(level, N, K, n))
    return k if hypergeom.cdf(k, N, K, n) <= level else k-1


def power(N, n, tracks=16, cap=.03, delta=.05):
    K = budget(N, [cap], pad=0)[0]+1
    h = n//2
    p = hypergeom.cdf(0, N, K, n)
    split = hypergeom.cdf(0, N-h, K, n-h) if K <= N-h else 0.
    wealth = float(np.exp(log_wealth(np.zeros((n, 1)), N, K, tracks, delta)[0]))
    lo, hi = 0, N
    while lo < hi:
        mid = (lo+hi)//2
        if hypergeom.cdf(0, N, K, mid) <= delta/tracks:
            hi = mid
        else:
            lo = mid+1
    return dict(N=N, n=n, K0=int(K), tracks=tracks, p0=float(p), alpha=delta/tracks,
                split_p0=float(split), M0=wealth, Mreq=tracks/delta, n_star=lo)


def tracks_pass(name, grid, S, counts, u, delta=.05):
    N, n = grid.x.N, len(S)
    K = budget(N, u, pad=0)+1
    tracks = grid.tracks
    if name == "Pareto Split":
        h = n//2
        first = grid.counts(S[:h])
        remain = K-first
        # Pareto layers in (estimated E,A,B, grid cost rank) on the first split.
        # Dominance requires an earlier cost rank, giving an acyclic recursion.
        layers = np.zeros(len(first), int)
        for k in range(1, len(first)):
            dominates = (first[:k] <= first[k]).all(axis=1)
            layers[k] = 1+layers[:k][dominates].max(initial=-1)
        seq = np.argsort(layers, kind="stable")
        split = counts-first
        thresholds = {v: critical(N-h, n-h, int(v), delta) for v in np.unique(remain)}
        passed = (split <= np.vectorize(thresholds.__getitem__)(remain)).all(axis=1)
        return seq[np.logical_and.accumulate(passed[seq])]
    if name == "Exact LTT":
        limit = [critical(N, n, int(k), delta/tracks) for k in K]
        passed = (counts <= limit).all(axis=1)
    elif name == "CascadeFilter":
        passed = (log_wealth(grid.losses(S), N, K, tracks, delta) >= np.log(tracks/delta)).all(axis=1)
    else:
        raise ValueError(name)
    seq = grid.position[:, ::-1]  # fixed early cutoff, decreasing late cutoff
    return seq[np.logical_and.accumulate(passed[seq], axis=1)]


def grid_rule(name, grid, S, counts, u=CAPS, reps=200):
    x, n = grid.x, len(S)
    if name == "Envelope CRC":
        # The suffix maximum is taken before summing over audited questions.
        envelope = np.maximum.accumulate(grid.losses(S)[::-1], axis=0)[::-1]
        candidates = np.flatnonzero((envelope.sum(axis=1)+1 <= budget(n, u)).all(axis=1))
    elif name in GRIDS[2:]:
        candidates = tracks_pass(name, grid, S, counts, u)
    else:
        if name == "Boot. CRC-C":
            rng = np.random.default_rng(np.random.SeedSequence([2026, *map(int, S)]))
            weights = rng.multinomial(n, np.full(n, 1/n), size=reps).astype(float)
            mat = grid.losses(S).transpose(1, 0, 2).reshape(n, -1).astype(float)
            resampled = (weights @ mat).reshape(reps, *counts.shape)
            penalty = (resampled-counts).max(axis=1).mean(axis=0)/n
        elif name == "Aldirawi-Grid":
            penalty = np.sqrt(np.log(len(u)*len(grid.t))/(2*n))
        elif name == "Det.-Stab.":
            # Distribution-free worst-case replace-one gap for a binary selected loss.
            penalty = 1.0
        elif name == "Empirical grid":
            penalty = 0.
        else:
            raise ValueError(name)
        candidates = np.flatnonzero((counts/n+penalty <= np.asarray(u)+1e-14).all(axis=1))
    called = membership(x.N, S)
    if len(candidates):
        k = int(np.min(candidates))
        a = grid.actions(k, np.arange(x.N))
        need = np.isfinite(grid.u[k]) & ((a == x.M) | (a == 0))
        return direct(x, S, a, called | need)
    return direct(x, S, 0, called)


def baseline(name, grid, S, counts=None, u=CAPS, reps=200):
    x = grid.x
    if name in ROUTERS:
        return router(name, x, S, u)
    if name == "Equal-split CRC":
        # Choose a policy on the first half. Fix its proposals and their order
        # before calibrating one nested prefix on the remaining audit.
        train, cal = S[:len(S)//2], S[len(S)//2:]
        k = np.flatnonzero((grid.counts(train) <= budget(len(train), u, pad=0)).all(axis=1))[0]
        a = grid.actions(k, np.arange(x.N))
        rows = np.flatnonzero((a > 0) & ~membership(x.N, train))
        rows = rows[np.lexsort((tie_keys(x.N)[rows], -x.s[rows, a[rows]-1]))]
        seen = rows[membership(x.N, cal)[rows]]
        spent = x.loss[seen, a[seen]].cumsum(axis=0)
        stop = np.flatnonzero((spent+1 > budget(len(cal), u)).any(axis=1))
        end = np.flatnonzero(rows == seen[stop[0]])[0]+1 if len(stop) else len(rows)
        out = np.zeros(x.N, np.int8)
        if (budget(len(cal), u) >= 1).all():
            out[rows[:end]] = a[rows[:end]]
        need = np.isfinite(grid.u[k]) & ((a == x.M) | (a == 0))
        return direct(x, S, out, membership(x.N, S) | need)
    if name in MONO or name in ("Matched scan", "Remainder to late"):
        return monotone(name, x, S, u)
    if name in SINGLE:
        j = SINGLE.index(name)+1
        return direct(x, S, j, j == x.M)
    return grid_rule(name, grid, S, grid.counts(S) if counts is None else counts, u, reps)
