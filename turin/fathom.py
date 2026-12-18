"""Fathom coordinates for the LinEph fit (``--fathom``).

elome's fathom coordinates (``elome.fathom``, elome >= 0.28) sample what a
light curve measures most directly in place of the transit's geometry:

    log_depth = ln X,  X = A(r, b) I(mu)/<I>   (the mid-transit depth)
    zeta      = -ln(-ln beta_f)                 (the chord; beta_f = b/(1+r)
                                                 when not grazing)
    log_t14   = ln T14                          (days)

They are a coordinate change only. turin's **model space is unchanged**:
:class:`FathomTransform` maps the sampler's unconstrained u to turin's own
``(k, beta, T14)`` columns, so the layout, the likelihood, every prior, the
products and the float64 reporting are exactly those of the default fit.
What changes is the u -> model map and its log-Jacobian.

The Jacobian. elome returns ``log|det d(r, b, ln rho*)/d(fathom)|`` at
fixed period and limb darkening. In its map ``r`` and ``b`` depend on
``log_depth`` and ``zeta`` alone (and the q); ``log_t14`` sets only ``a``.
So the 3x3 matrix is block triangular, and turin's

    log|det d(k, beta, T14)/d(fathom)|
        = elome's - ln|d ln rho*/d ln T14|_(r, b, P) + ln T14 - ln bound(k)

where ``ln T14`` is ``d T14/d ln T14``, ``bound(k)`` is ``b``'s upper limit
under the b prior (``beta = b / bound(k)``; 1+k transiting, 1-k
non-grazing), and, with ``theta = pi T14/P``,

    ln|d ln rho*/d ln T14| = ln(3 theta cos theta / sin theta)
                             + ln(1 - b^2 / a^2),

the term elome adds for ``ln rho*`` (elome writes the second part as
``-ln(1 + b^2 sin^2 theta / ((1+k)^2 - b^2))``, the same by the circular
duration relation; from its ``a`` it needs no cancelling difference near
external tangency). Checked against a float64
finite-difference Jacobian over 800 random geometries, quadratic and
hybrid4, grazing included, to 2e-7 (``tests/test_fathom.py``).

The dP and q columns pass through unchanged (the map depends on them, which
leaves the determinant block triangular), so turin's prior -- uniform
``k``, ``beta``, ``T14`` in their boxes plus the b-k terms in the
likelihood -- holds exactly. The boxes are imposed as a mask: outside them
the log-density is -inf. A transform built from the layout's own
``ParamSpec`` s keeps the prior proper in anvil's eyes, so anvil's SMC (and
the flow trained from it) draw from turin's prior through
:meth:`FathomTransform.from_model_np`.

elome built fathom coordinates for ensemble samplers: the map is only once
differentiable where the chord touches the limb from inside (b = 1 - k),
and the box on k becomes a curved wall in these coordinates. So the LinEph
fit samples them with the ensemble (or in a flow), never ChEES.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

#: the fathom coordinates, in the order they take k's, beta's and T14's
#: columns of u
NAMES = ("log_depth", "zeta", "log_t14")
#: turin's columns they replace, in that order
REPLACES = ("k", "beta", "T14")

#: a/R* > 1 + k needs T14 < P/2; prior draws are held this far inside it
_T14_MARGIN = 1e-9
#: b = 0 lies at zeta = -inf, and b = 1 + k at external tangency
_B_EDGE = 1e-9
#: Where elome's map is evaluated; outside, the density is -inf. These cut
#: no prior mass that matters: zeta = -4 is b/(1+k) = 2e-24 and 16 is past
#: any geometry at depths of 1e-6 to 1e-1 (elome's float32 gradient is NaN
#: from zeta ~ 18); log_depth = -40 is a depth of 4e-18, 1 beyond any
#: k <= 1; log_t14 = -20 is T14 = 2e-9 d (below ~-24 elome's float32
#: gradient is NaN even where the point is valid).
_CLAMP = {"log_depth": (-40.0, 1.0), "zeta": (-4.0, 16.0),
          "log_t14": (-20.0, 5.0)}
#: A point with a geometry, where an invalid row is evaluated instead, so
#: no NaN from elome's internals reaches the gradient of a -inf row (the
#: oblate path's stand-in, ``likelihood.oblate_fields``): depth 1e-3, the
#: chord at b/(1+k) = 1/e, T14 = P/50.
_SAFE = (math.log(1e-3), 0.0, math.log(0.02))


def _bound(k, b_prior):
    if b_prior == "transiting":
        return 1.0 + k
    if b_prior == "nongrazing":
        return 1.0 - k
    raise ValueError(f"fathom coordinates need --bprior=transiting or "
                     f"nongrazing, not {b_prior!r}")


def _anvil_transform():
    import anvil

    return anvil.Transform


class FathomTransform(_anvil_transform()):
    """u -> turin's LinEph model space through fathom coordinates.

    ``specs`` are the layout's own (names, boxes, report offsets, priors),
    so everything anvil derives from them -- names, ``to_physical``, the
    prior's normaliser and properness, ``sample_prior_model`` -- is the
    default fit's. In u the columns of ``k``, ``beta`` and ``T14`` hold
    ``log_depth``, ``zeta`` and ``log_t14`` themselves (unit scale); every
    other column keeps anvil's map.
    """

    def __init__(self, specs, *, law, b_prior, P_ref):
        super().__init__(specs)
        self.law = law
        self.b_prior = b_prior
        _bound(0.0, b_prior)                       # refuse "box" here
        self.P_ref = float(P_ref)
        idx = {n: i for i, n in enumerate(self.names)}
        self._i = tuple(idx[n] for n in REPLACES)
        self._iP = idx["dP"]
        from .model import ld_names

        self._iq = tuple(idx[n] for n in ld_names(law))
        lo = np.array([s.lo for s in specs], dtype=np.float64)
        hi = np.array([s.hi for s in specs], dtype=np.float64)
        ik, ib, it = self._i
        self._box = dict(k=(lo[ik], hi[ik]), beta=(lo[ib], hi[ib]),
                         T14=(lo[it], hi[it]))
        # what anvil's own map adds for the three columns at u = 0, removed
        # from its summed log-Jacobian (those columns are not anvil's)
        w = hi[list(self._i)] - lo[list(self._i)]
        self._anvil_lj0 = float(np.sum(np.log(w) - 2.0 * math.log(2.0)))
        self._fmask = np.zeros(self.dim, dtype=bool)
        self._fmask[list(self._i)] = True
        self._fmask_mx = mx.array(self._fmask)

    # -- shared algebra, numpy (float64) or MLX ----------------------------

    def _geometry(self, xp, f, P, q):
        """elome's map plus turin's validity: (r, b, a, lj, valid)."""
        from elome.fathom import fathom_to_physical

        inside = None
        for x, name in zip(f, NAMES):
            lo, hi = _CLAMP[name]
            ok = (x > lo) & (x < hi)
            inside = ok if inside is None else inside & ok
        ld, z, lt = (xp.clip(x, *_CLAMP[n]) for x, n in zip(f, NAMES))
        r, b, a, _, lj = fathom_to_physical(ld, z, lt, P, q, self.law)
        beta = b / _bound(r, self.b_prior)
        T14 = xp.exp(lt)
        (k_lo, k_hi), (b_lo, b_hi), (t_lo, t_hi) = (
            self._box["k"], self._box["beta"], self._box["T14"])
        valid = (inside & (lj > -xp.inf) & (r > k_lo) & (r < k_hi)
                 & (beta > b_lo) & (beta < b_hi) & (T14 > t_lo)
                 & (T14 < t_hi) & (b < a)
                 & (math.pi * T14 / P < 0.5 * math.pi))
        return r, b, a, lj, valid

    def _map(self, xp, f, P, q):
        """(log_depth, zeta, log_t14), P, q -> (k, beta, T14, log_jac,
        valid), log_jac being turin's, 0 where not valid.

        Two passes: the first finds which rows have a geometry inside
        turin's boxes; the second evaluates elome only there, and at
        :data:`_SAFE` elsewhere."""
        if xp is mx:
            valid = mx.stop_gradient(
                self._geometry(xp, tuple(mx.stop_gradient(x) for x in f),
                               mx.stop_gradient(P), mx.stop_gradient(q))[4])
            safe = (_SAFE[0], _SAFE[1], _SAFE[2] + mx.log(P))
            f = tuple(mx.where(valid, x, s) for x, s in zip(f, safe))
            r, b, a, lj, _ = self._geometry(xp, f, P, q)
        else:
            r, b, a, lj, valid = self._geometry(xp, f, P, q)
        lt = f[2]
        bound = _bound(r, self.b_prior)
        T14 = xp.exp(lt)
        th = math.pi * T14 / P
        # ln|d ln rho*/d ln T14| = ln(3 th cot th) + ln(1 - b^2/a^2), with
        # elome's own a: it forms a from 4 r g, so this needs no cancelling
        # (1 + k)^2 - b^2 (which cost 0.05 nats in float32 at 1 + k - b =
        # 4e-4)
        ljt = (xp.log(3.0 * th * xp.cos(th) / xp.sin(th))
               + xp.log1p(-(b / a) * (b / a)))
        out = lj - ljt + lt - xp.log(bound)
        return r, b / bound, T14, xp.where(valid, out, 0.0), valid

    # -- in-graph (float32 on the GPU, differentiable) ---------------------

    def _fathom_mx(self, u):
        base = super().to_model(u)
        P = self.P_ref + base[:, self._iP]
        q = mx.stack([base[:, i] for i in self._iq], axis=-1)
        f = tuple(u[:, i] for i in self._i)
        return base, self._map(mx, f, P, q)

    def to_model(self, u):
        base, (k, beta, T14, _, _) = self._fathom_mx(u)
        new = dict(zip(self._i, (k, beta, T14)))
        return mx.stack([new[j] if j in new else base[:, j]
                         for j in range(self.dim)], axis=-1)

    def log_det_jac(self, u):
        _, (_, _, _, lj, valid) = self._fathom_mx(u)
        rest = super().log_det_jac(mx.where(self._fmask_mx, 0.0, u))
        total = rest - self._anvil_lj0 + lj
        return mx.where(valid, total, -mx.inf)

    # -- host side (float64) ------------------------------------------------

    def _fathom_np(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=np.float64))
        base = super().model_np(u)
        P = self.P_ref + base[:, self._iP]
        q = base[:, list(self._iq)]
        f = tuple(u[:, i] for i in self._i)
        with np.errstate(all="ignore"):
            return u, base, self._map(np, f, P, q)

    def model_np(self, u):
        u = np.asarray(u, dtype=np.float64)
        shape = u.shape
        _, base, (k, beta, T14, _, _) = self._fathom_np(u.reshape(-1, self.dim))
        out = base.copy()
        for j, col in zip(self._i, (k, beta, T14)):
            out[:, j] = col
        return out.reshape(shape)

    def log_det_jac_np(self, u):
        u = np.asarray(u, dtype=np.float64)
        shape = u.shape[:-1]
        u2, _, (_, _, _, lj, valid) = self._fathom_np(u.reshape(-1, self.dim))
        uz = np.where(self._fmask, 0.0, u2)
        rest = super()._log_jac_np(uz).sum(axis=-1)
        total = np.where(valid, rest - self._anvil_lj0 + lj, -np.inf)
        return total.reshape(shape)

    def _log_jac_np(self, u):
        """Per-column log|d model / du| -- anvil reports a Laplace sd from
        it, as if the map were diagonal. For the fathom columns it is the
        diagonal of the true Jacobian (central differences), which is what
        that report can use; the determinant is :meth:`log_det_jac_np`."""
        u = np.atleast_2d(np.asarray(u, dtype=np.float64))
        lj = super()._log_jac_np(u)
        for j in self._i:
            h = 1e-6
            up, dn = u.copy(), u.copy()
            up[:, j] += h
            dn[:, j] -= h
            d = (self.model_np(up)[:, j] - self.model_np(dn)[:, j]) / (2 * h)
            with np.errstate(divide="ignore"):
                lj[:, j] = np.log(np.abs(d))
        return lj

    def from_model_np(self, v):
        """turin's model space -> u. Points on a box's edge are moved just
        inside it (b = 0 is zeta = -inf; T14 = P/2 has no orbit)."""
        from elome.fathom import physical_to_fathom

        v = np.asarray(v, dtype=np.float64)
        shape = v.shape
        v = v.reshape(-1, self.dim)
        u = super().from_model_np(v)
        ik, ib, it = self._i
        k = np.clip(v[:, ik], 1e-9, 1.0 - 1e-9)
        P = self.P_ref + v[:, self._iP]
        q = v[:, list(self._iq)]
        b = np.clip(v[:, ib] * _bound(k, self.b_prior), _B_EDGE,
                    1.0 + k - _B_EDGE)
        T14 = np.clip(v[:, it], 1e-12, (0.5 - _T14_MARGIN) * P)
        st = np.sin(math.pi * T14 / P)
        a = np.sqrt(b * b + (1.0 + k - b) * (1.0 + k + b) / (st * st))
        ld, z, lt = physical_to_fathom(k, b, P, q, a=a, limb_dark=self.law)
        for j, col in zip(self._i, (ld, z, lt)):
            u[:, j] = col
        return u.reshape(shape)


def describe(layout):
    """One log line on what --fathom samples."""
    return ("  coordinates: fathom (elome) -- log_depth, zeta, log_t14 in "
            "place of k, beta, T14, with the Jacobian that keeps turin's "
            "prior; sampled with the ensemble")
