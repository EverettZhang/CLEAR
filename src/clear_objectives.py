"""Two decisions on CLEAR's original local policies. No grid search."""
import numpy as np
from .clear_cost import CostRouter
from .core import membership
from .clear_plus import _build_gr_ledgers
from .recovery import admits


class BalanceRouter(CostRouter):
    """Price early local admissions against the remaining risk in the scan."""
    def __init__(self, x, margin, audit_size, *, all_exposed=False):
        super().__init__(x, margin)
        early = self.gr_passes_cfg[0]
        # One additional dissent in the observed local votes. A priority proxy,
        # not a confidence bound on the probability of a wrong answer.
        dissent = np.rint(5 * (1 - x.s[:, :-1])).sum(1)
        uncertainty = (1 + dissent) / (5 * (x.M-1) + 1)
        length = x.tok[:, -2, 0].astype(float)
        value = 1 + length / length.mean()
        # Expected number of exposed items in a uniform augmented audit containing i.
        # This is a read-only admission condition. Charge actual losses only.
        h = early['need'].astype(np.int64)
        exposure = 1 + audit_size * (x.g.sum(0) - x.g) / (x.N-1)
        if all_exposed:
            exposure = audit_size + 1
        units = np.ceil(exposure * (uncertainty / value)[:, None]).astype(np.int64)
        early['need'] = h * np.maximum(1, units)


def projected_yields(router, S, b, rows):
    """Replay visible donor scenarios against each candidate's own closing ledger."""
    x = router.x
    g, cap, _ = router._get_grid_and_cap1(b)
    count = g.counts(S)
    F = np.flatnonzero((count<=cap).all(axis=1))
    # W1c: any nonzero local answer in this window is equivalent.
    prefix = g.table[F[0],rows]!=0
    d = np.empty(len(rows),int)
    remaining = np.arange(len(rows))
    for k in F:
        i = rows[remaining]
        a = g.table[k,i]
        need = x.g[i] if router.maxima is None else router.maxima[i,a]
        stop = (a==0) | (need<=cap[k]-count[k]).all(1)
        d[remaining[stop]] = k
        remaining = remaining[~stop]
        if not len(remaining):
            break
    # Neighbors supply late rank, eligibility, and observable agreement, never a gold label.
    dist = np.zeros((len(rows),len(S)))
    for z in router.features.T:
        dist += (z[rows,None]-z[S])**2
    width = int(np.ceil(np.sqrt(len(S))))
    donors = S[np.argpartition(dist,width-1,axis=1)[:,:width]]
    p = np.zeros(len(rows))
    passes = router.gr_passes_cfg
    _,late,local,rest = passes
    for k in np.unique(d):
        group = np.flatnonzero(d==k)
        i,j = rows[group],donors[group]
        deferred = S[g.table[k,S]==0]
        _,pool,mid,end = _build_gr_ledgers(x,deferred,b-count[k],passes)
        need = np.broadcast_to(x.g[i,None,:], (*j.shape,3)).copy()
        if x.task in ('FinQA','FinanceBench'):
            need[:,:,1] = late['need'][j,1]
        if x.task=='AGNews':
            need[:,:,1] *= x.pred[j,-1]=='Sports'
            need[:,:,2] *= x.pred[j,-1]=='Business'
        def allowed(ledger,gate):
            ranks,balance = ledger
            before = balance[np.searchsorted(ranks,gate['rank'][j])]
            return gate['elig'][j] & (before>=need).all(2)
        first = allowed(pool,late)
        retry = local['elig'][i] & admits(mid,local['rank'],i,local['need'])
        same = (g.keys[j,x.M]==g.keys[j,x.M-1])
        accept = ~prefix[group,None] | same
        hits = np.where(first,accept,retry[:,None] | (allowed(end,rest) & accept))
        p[group] = hits.mean(1)
    return p


def price_order(tie, rows, cost, p):
    ratio = np.divide(cost,p,out=np.full_like(cost,np.inf),where=p>0)
    return np.lexsort((tie[rows],ratio))


def queue(router, S, b, called):
    """Estimate prices from audited prompt lengths and yields from audited neighbors."""
    x = router.x
    rows = np.flatnonzero(called & ~membership(x.N, S))
    p, old_cost = router.forecast(S, b, rows)
    length = x.tok[:, -2, 0].astype(float)
    u = length[S]
    v = x.tok[S, -1, 0].astype(float)
    centered = u - u.mean()
    den = centered @ centered
    slope = (centered @ (v - v.mean())) / den if den else 0.
    prompt = v.mean() + slope*(length[rows] - u.mean())
    cost = np.maximum(1., prompt) + x.tok[S, -1, 1].mean()
    contextual = projected_yields(router,S,b,rows)
    order = price_order(router.tie,rows,cost,contextual)
    return rows, p, old_cost, cost, order, contextual


def static_keep(S, N, rows, p, cost, tie, retention=.90):
    order = price_order(tie,rows,cost,p)
    k = np.searchsorted(np.cumsum(p[order]), retention*p.sum())+1 if p.any() else 0
    keep = membership(N, S)
    keep[rows[order[:k]]] = True
    return keep


def sequential_keep(S, N, rows, p, order, released, retention=.90):
    """Request the next result only until observed yield covers forecast residual demand."""
    keep = membership(N, S)
    # suffix[k] is predicted releases after k observed calls.
    suffix = np.r_[np.cumsum(p[order][::-1])[::-1], 0.]
    hits = 0
    for k, i in enumerate(rows[order]):
        if hits >= retention*(hits + suffix[k]):
            break
        keep[i] = True
        hits += int(released(i))
    return keep


def guaranteed_keep(S, N, rows, p, cost, tie, released):
    """Keep at least 9/10 of all attainable releases in the late queue, pathwise."""
    # Unmet requirement is 9 * remaining - successes. A new call reduces
    # it by 9 or 10. Prioritize expected deficit reduction per predicted token.
    order = np.lexsort((tie[rows], cost/(9+p)))
    keep = membership(N,S)
    hits = 0
    for k,i in enumerate(rows[order]):
        if hits >= 9*(len(rows)-k):
            break
        keep[i] = True
        hits += int(released(i))
    return keep
