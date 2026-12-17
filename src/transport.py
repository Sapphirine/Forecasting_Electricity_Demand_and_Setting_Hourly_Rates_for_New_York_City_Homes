"""Independent HiGHS allocation with either pooled or per-origin receiving capacity."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .pricing import STANDARD


def transport(base, flex, rates, active, room, behavior=STANDARD, *, pooled=True):
    """Maximize gross savings less inconvenience over positive-benefit arcs.

    A zero shift is always feasible. No LP equality is needed for energy because
    the load vector is reconstructed from the same outbound and inbound flows.
    Use one block-diagonal solve per civil day rather than a solver startup per home.
    """
    homes, n = base.shape
    base = np.maximum(base, 0.)
    supply = np.clip(flex, 0., base) * active[:, None] * behavior.eligible_share
    offsets = np.arange(n)[None, :] - np.arange(n)[:, None]
    allowed = (abs(offsets) <= behavior.window) & (offsets != 0)
    if behavior.delay_only:
        allowed &= offsets > 0
    gain = rates[:, None] - rates[None, :] - behavior.inconvenience * abs(offsets)
    who, start, end = np.nonzero((supply[:, :, None] > 0) & allowed & (gain > 1e-12))
    if not len(start):
        return base.copy(), np.zeros_like(base), 0., 0.
    source = who * n + start
    dest = who * n + end
    capacity = np.repeat(room, n)
    m = homes * n
    cols = np.arange(len(start))
    incidence = coo_matrix((np.ones(2 * len(start)), (np.r_[source, m + dest], np.tile(cols, 2))),
                           shape=(2 * m, len(start))).tocsr()
    bounds = (0, None) if pooled else np.c_[np.zeros(len(start)), room[who] / allowed.sum(axis=0)[end]]
    lp = linprog(-gain[start, end], A_ub=incidence, b_ub=np.r_[supply.ravel(), capacity],
                 bounds=bounds, method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                                         "dual_feasibility_tolerance": 1e-9})
    if not lp.success:
        raise ValueError(lp.message)
    sent = np.bincount(source, weights=lp.x, minlength=m).reshape(base.shape)
    received = np.bincount(dest, weights=lp.x, minlength=m).reshape(base.shape)
    use = base - sent + received
    if (np.any(lp.x < -1e-8) or np.any(sent > supply + 1e-8)
            or np.any(received > room[:, None] + 1e-8) or np.any(use < -1e-8)):
        raise ValueError("Transport constraint failed")
    np.testing.assert_allclose(use.sum(axis=1), base.sum(axis=1), atol=1e-8, rtol=0.)
    discomfort = behavior.inconvenience * (lp.x @ abs(start - end))
    np.testing.assert_allclose(((base - use) @ rates).sum() - discomfort, -lp.fun, atol=1e-8)
    return use, sent, lp.x[end < start].sum(), -lp.fun
