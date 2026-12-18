"""--fathom: elome's fathom coordinates under turin's model space.

The transform must keep turin's prior exactly, so the tests check its
log-determinant against a float64 finite-difference Jacobian of the whole
u -> model map, its inverse, its float32 path against float64, the box
mask, and -- through an ensemble run on the prior alone -- that sampling
in these coordinates reproduces turin's (b, k) prior and uniform T14.
"""

import math

import mlx.core as mx
import numpy as np
import pytest

from turin import params

elome = pytest.importorskip("elome")
if tuple(int(x) for x in elome.__version__.split(".")[:2]) < (0, 28):
    pytest.skip("--fathom needs elome >= 0.28", allow_module_level=True)

EPH = dict(period=3.7, epoch=130.0, duration=2.5, depth=900.0)
CASES = [("quadratic", "transiting"), ("hybrid4", "transiting"),
         ("quadratic", "nongrazing")]


def _pair(law, b_prior, eph=EPH):
    lay = params.lineph_layout(eph, law=law, b_prior=b_prior, fathom=True)
    nat = params.lineph_layout(eph, law=law, b_prior=b_prior)
    return lay, lay.transform(), nat.transform()


@pytest.mark.parametrize("law,b_prior", CASES)
def test_inverse_and_the_untouched_columns(law, b_prior):
    """model -> u -> model is the identity on turin's prior draws, and every
    column other than k, beta, T14 is anvil's own map."""
    lay, T, T0 = _pair(law, b_prior)
    v = T0.sample_prior_model(500, np.random.default_rng(1))
    u = T.from_model_np(v)
    assert np.all(np.isfinite(u))
    np.testing.assert_allclose(T.model_np(u), v, rtol=0, atol=1e-10)
    u0 = T0.from_model_np(v)
    for name in lay.names:
        if name not in ("k", "beta", "T14"):
            i = lay.index(name)
            np.testing.assert_array_equal(u[:, i], u0[:, i])


@pytest.mark.parametrize("law,b_prior", CASES)
def test_log_det_is_the_full_jacobian(law, b_prior):
    """log|det d model/du| over all columns (the fathom block depends on dP
    and q) against central differences of the float64 map. The derivation
    is in turin.fathom: elome's log-Jacobian is for (r, b, ln rho*), turin's
    for (k, beta, T14)."""
    lay, T, T0 = _pair(law, b_prior)
    rng = np.random.default_rng(2)
    u = T.from_model_np(T0.sample_prior_model(40, rng))
    d = lay.dim
    for row in u:
        J = np.empty((d, d))
        for j in range(d):
            e = np.zeros(d)
            e[j] = 1e-6
            J[:, j] = (T.model_np(row + e) - T.model_np(row - e)) / 2e-6
        fd = math.log(abs(np.linalg.det(J)))
        assert T.log_det_jac_np(row[None])[0] == pytest.approx(fd, abs=2e-5)


@pytest.mark.parametrize("law,b_prior", CASES)
def test_float32_path_matches_float64(law, b_prior):
    lay, T, T0 = _pair(law, b_prior)
    u = T.from_model_np(T0.sample_prior_model(400, np.random.default_rng(3)))
    u32 = u.astype(np.float32)
    U = mx.array(u32)
    u64 = u32.astype(np.float64)
    np.testing.assert_allclose(np.array(T.to_model(U)), T.model_np(u64),
                               rtol=0, atol=1e-4)
    err = np.abs(np.array(T.log_det_jac(U)) - T.log_det_jac_np(u64))
    assert np.median(err) < 1e-4 and np.max(err) < 1e-2
    g = np.array(mx.grad(lambda x: mx.sum(T.log_det_jac(x)))(U))
    assert np.all(np.isfinite(g))


def test_outside_the_box_is_minus_infinity():
    """k beyond its box (a depth no k <= 1 gives), T14 beyond its box, and
    a non-grazing prior's grazing chord all have zero prior: -inf, with a
    finite gradient so one bad walker cannot poison a batch."""
    lay, T, T0 = _pair("quadratic", "nongrazing")
    v = T0.sample_prior_model(1, np.random.default_rng(4))
    u = np.repeat(T.from_model_np(v), 3, axis=0)
    u[0, lay.index("k")] = 2.0                 # log depth: X = e^2
    u[1, lay.index("T14")] = math.log(10 * EPH["duration"] / 24)
    # a grazing chord: zeta at beta_f -> 1
    u[2, lay.index("beta")] = 30.0
    U = mx.array(u.astype(np.float32))
    assert np.all(np.isneginf(np.array(T.log_det_jac(U))))
    assert np.all(np.isneginf(T.log_det_jac_np(u)))
    g = np.array(mx.grad(lambda x: mx.sum(mx.where(
        mx.isfinite(T.log_det_jac(x)), T.log_det_jac(x), 0.0)))(U))
    assert np.all(np.isfinite(g))


def test_box_b_prior_is_refused():
    with pytest.raises(ValueError, match="bprior"):
        params.lineph_layout(EPH, b_prior="box", fathom=True)
    with pytest.raises(ValueError, match="round planet"):
        params.lineph_layout(EPH, law="hybrid4", oblate=True, fathom=True)


@pytest.mark.slow
def test_sampling_the_prior_in_fathom_coordinates_gives_turins_prior():
    """The ensemble on turin's prior alone (the b-k terms, no data), in
    fathom coordinates: k and T14 uniform, beta and q as turin's prior
    draws by rejection. Quantiles within 0.02 of their box."""
    import anvil

    lay, T, T0 = _pair("quadratic", "transiting")

    def model_log_prob(v):
        return params.bk_log_prior(v[:, lay.index("beta")],
                                   v[:, lay.index("k")], lay.b_prior)

    tgt = anvil.TransformedLogDensity(model_log_prob, T)
    rng = np.random.default_rng(5)
    u0 = mx.array(T.from_model_np(T0.sample_prior_model(256, rng))
                  .astype(np.float32))
    res = anvil.run(anvil.EnsembleKernel(tgt, seed=0), tgt, u0,
                    n_warmup=400, n_samples=1600, seed=0)
    draws = T.model_np(np.asarray(res.get_chain(flat=True), np.float64))

    # turin's prior by rejection from the box: bk <= log 2
    v = T0.sample_prior_model(400_000, rng)
    with mx.stream(mx.cpu):
        bk = np.array(model_log_prob(mx.array(v, dtype=mx.float64)))
    ref = v[rng.uniform(size=len(v)) < np.exp(bk) / 2.0]

    qs = np.linspace(0.1, 0.9, 9)
    for name in ("k", "beta", "T14", "q1", "q2"):
        i = lay.index(name)
        width = lay.hi[i] - lay.lo[i]
        diff = np.abs(np.quantile(draws[:, i], qs) - np.quantile(ref[:, i], qs))
        assert np.max(diff) < 0.02 * width, (name, diff / width)


@pytest.mark.parametrize("law", ["quadratic", "hybrid4"])
def test_no_nan_gradient_anywhere_in_u(law):
    """Over a grid far beyond the boxes (where the density is -inf) and
    through them, the float32 gradient of the map and its log-Jacobian is
    finite: invalid rows are evaluated at a stand-in point, and the ranges
    where elome's own float32 gradient fails (zeta > 18, T14 < 1e-10 d)
    are outside the clamp."""
    import itertools

    eph = dict(period=0.6, epoch=130.0, duration=1.5, depth=900.0)
    lay, T, T0 = _pair(law, "transiting", eph)
    base = T0.from_model_np(T0.sample_prior_model(
        1, np.random.default_rng(0)))[0]
    rows = []
    for f in itertools.product(np.linspace(-45, 3, 17),
                               np.linspace(-6, 20, 14),
                               np.linspace(-32, 6, 8)):
        r = base.copy()
        r[[lay.index(n) for n in ("k", "beta", "T14")]] = f
        rows.append(r)
    U = mx.array(np.array(rows, np.float32))
    assert np.isfinite(np.array(T.log_det_jac(U))).sum() > 100
    for fn in (T.to_model, T.log_det_jac):
        g = np.array(mx.grad(lambda x: mx.sum(mx.where(
            mx.isfinite(fn(x)), fn(x), 0.0)))(U))
        assert np.all(np.isfinite(g))
