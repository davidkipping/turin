"""Output products, in hurin's formats, plus resume state.

Filenames and columns deliberately match hurin exactly, so existing analysis
scripts keep working: 7 products for a LinEph fit, 9 for a TTV fit. Every one
carries provenance -- turin's version and the exact command that produced it.

One hurin convention is load-bearing and easy to get wrong: the version
comment goes on **line 2** of a CSV, *after* the column header, because
``np.genfromtxt(names=True)`` treats a leading comment line as the header row.
Likewise the version member of a chains tarball is appended *after* the CSV,
because readers take ``getmembers()[0]``.
"""

from __future__ import annotations

import io
import os
import pickle
import re
import sys
import tarfile
from dataclasses import dataclass, field

import numpy as np

from . import MODEL_REV, __version__
from . import model as _model

#: Filename tag for the current run, set by the CLI (--tag). Namespaces a run
#: into an independent auto-resume lineage.
_RUN_TAG = None


def set_run_tag(tag):
    """Set the filename tag. ``None`` clears it."""
    global _RUN_TAG
    if tag is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError(f"--tag must be [A-Za-z0-9_-]+, got {tag!r}")
    _RUN_TAG = tag
    return _RUN_TAG


def tag_part():
    """``.<tag>`` inserted before every product extension, or ``""``."""
    return f".{_RUN_TAG}" if _RUN_TAG else ""


def launch_command():
    """The command that produced a product, for provenance stamping."""
    return " ".join([os.path.basename(sys.argv[0])] + sys.argv[1:])


_RUN_STATUS = ""


def set_run_status(status):
    """A note appended to every provenance line: '' once a fit has converged,
    'in progress: ...' between rounds, 'UNCONVERGED: ...' at the draw cap."""
    global _RUN_STATUS
    _RUN_STATUS = status or ""


def provenance():
    """The stamp on line 2 of every CSV: version, model revision, command,
    and the fit's status when it has not converged."""
    stamp = f"# turin {__version__} rev{MODEL_REV} | {launch_command()}"
    return stamp + (f" | {_RUN_STATUS}" if _RUN_STATUS else "")


def product_path(outdir, target, mode, name, ext):
    return os.path.join(outdir,
                        f"{target}_{mode}_{name}{tag_part()}.{ext}")


def _write_csv(path, header, rows, log=None):
    """Write a CSV with the header first and provenance on line 2."""
    with open(path, "w") as fh:
        fh.write(header + "\n")
        fh.write(provenance() + "\n")
        for row in rows:
            fh.write(row + "\n")
    if log:
        log(f"    wrote {os.path.basename(path)}")
    return path


def _fmt(v):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) \
        else f"{v:.10e}"


# -- posterior summaries -----------------------------------------------

def summarize(draws, names, rhat=None, ess_bulk=None, ess_tail=None):
    """Median, std and 16th/84th percentiles per parameter, plus diagnostics.

    ``draws``: ``(n_samples, dim)`` in physical units.
    """
    out = {}
    for i, name in enumerate(names):
        vals = np.asarray(draws[:, i], dtype=np.float64)
        lo, med, hi = np.percentile(vals, [16, 50, 84])
        out[name] = {
            "median": float(med), "std": float(np.std(vals)),
            "lo": float(lo), "hi": float(hi),
            "rhat": None if rhat is None else float(rhat[i]),
            "ess_bulk": None if ess_bulk is None else float(ess_bulk[i]),
            "ess_tail": None if ess_tail is None else float(ess_tail[i]),
        }
    return out


def export_summary(outdir, target, mode, summary, *, extra=None, log=None):
    """(i) Parameter statistics and convergence diagnostics."""
    rows = []
    for name, e in summary.items():
        ess_b = "" if e["ess_bulk"] is None else f"{e['ess_bulk']:.0f}"
        ess_t = "" if e["ess_tail"] is None else f"{e['ess_tail']:.0f}"
        rhat = "" if e["rhat"] is None else f"{e['rhat']:.10f}"
        rows.append(f"{name},{_fmt(e['median'])},{_fmt(e['std'])},"
                    f"{_fmt(e['lo'])},{_fmt(e['hi'])},{rhat},{ess_b},{ess_t}")
    for name, e in (extra or {}).items():
        rows.append(f"{name},{_fmt(e['median'])},{_fmt(e['std'])},"
                    f"{_fmt(e['lo'])},{_fmt(e['hi'])},,,")
    return _write_csv(
        product_path(outdir, target, mode, "summary", "csv"),
        "Parameter,Median,Std,16th,84th,R-hat,Bulk_ESS,Tail_ESS", rows, log)


#: Rows formatted per chunk when streaming the chains CSV to disk.
_CSV_CHUNK_ROWS = 50_000


def export_chains(outdir, target, mode, columns, arrays, *, thin=1,
                  n_total=None, log=None):
    """(ii) The joint posterior, gzipped CSV inside a tarball.

    The version member is appended *after* the CSV: hurin's readers take
    ``getmembers()[0]`` to find the data.

    ``thin`` > 1 means ``arrays`` is a systematic subsample (every
    ``thin``-th draw of every chain) of ``n_total`` draws; the provenance
    line says so, so a reader never mistakes it for the full set. The CSV is
    formatted in chunks into a temporary file rather than built as one
    string: at the draw cap that string was ~1.6 GB and took ~4 minutes.
    """
    path = product_path(outdir, target, mode, "chains", "csv.tar.gz")
    data = np.column_stack([np.asarray(a, dtype=np.float64) for a in arrays])
    note = provenance()
    if thin > 1:
        note += (f" | thinned 1/{thin}: {len(data)} of "
                 f"{n_total if n_total is not None else '?'} draws")
    member = os.path.basename(path).replace(".tar.gz", "")
    fmt = ",".join(["%.10e"] * data.shape[1])

    tmp = path + ".csv.tmp"
    try:
        with open(tmp, "w") as fh:
            fh.write(",".join(columns) + "\n")
            fh.write(note + "\n")
            for s in range(0, len(data), _CSV_CHUNK_ROWS):
                np.savetxt(fh, data[s:s + _CSV_CHUNK_ROWS], fmt=fmt)
        with tarfile.open(path, "w:gz") as tar:
            tar.add(tmp, arcname=member)
            ver = (f"turin {__version__} rev{MODEL_REV}\n"
                   f"{launch_command()}\n").encode()
            vinfo = tarfile.TarInfo(name="turin_version.txt")
            vinfo.size = len(ver)
            tar.addfile(vinfo, io.BytesIO(ver))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    if log:
        log(f"    wrote {os.path.basename(path)} "
            f"({os.path.getsize(path) / 1e6:.1f} MB)")
    return path


def export_logrho(outdir, target, mode, log10_rho, *, log=None):
    """(iii) The derived stellar-density posterior, one column."""
    rows = [f"{v:.10e}" for v in np.asarray(log10_rho, dtype=np.float64)]
    return _write_csv(product_path(outdir, target, mode, "logrho", "csv"),
                      "log10_rho", rows, log)


def export_lcdata(outdir, target, mode, epoch_data, model, *, log=None):
    """(iv) The data that was fitted, with the best-fit model beside it.

    Padded slots are dropped and the rows sorted by time, as hurin does. A
    Gaia fit (``epoch_data`` with ``band``) adds a ``band`` column (G, BP,
    RP); ``flux_err`` stays the catalogue's, before the fitted error scale.
    """
    mask = np.asarray(epoch_data["mask"]) > 0
    t = np.asarray(epoch_data["times_padded"], dtype=np.float64)[mask]
    f = np.asarray(epoch_data["flux_padded"], dtype=np.float64)[mask]
    e = np.asarray(epoch_data["ferr_padded"], dtype=np.float64)[mask]
    m = np.asarray(model, dtype=np.float64)[mask]
    order = np.argsort(t)
    if "band" in epoch_data:
        from .data.gaia import BANDS
        order = np.argsort(t, kind="stable")
        b = np.broadcast_to(np.asarray(epoch_data["band"])[:, None],
                            mask.shape)[mask]
        rows = [f"{t[i]:.10e},{f[i]:.10e},{e[i]:.10e},{m[i]:.10e},"
                f"{BANDS[b[i]]}" for i in order]
        return _write_csv(product_path(outdir, target, mode, "lcdata", "csv"),
                          "time,flux,flux_err,model_flux,band", rows, log)
    rows = [f"{t[i]:.10e},{f[i]:.10e},{e[i]:.10e},{m[i]:.10e}" for i in order]
    return _write_csv(product_path(outdir, target, mode, "lcdata", "csv"),
                      "time,flux,flux_err,model_flux", rows, log)


def export_mle(outdir, target, name, fit, *, mode="lineph_mle", log=None):
    """A ``--mle`` fit (:class:`turin.mle.MleFit`): the best fit, one row per
    parameter (physical units, as the summary's, limb darkening included;
    a TTV fit's ``dtau_n`` as absolute times), then the derived rows, then
    the fit's ``lnL``, ``n_points``, ``n_params`` (the baseline coefficients
    included), ``BIC`` and ``AIC``. No uncertainties. Notes are ``#`` lines,
    which readers skip. ``mode``: ``lineph_mle`` or ``ttv_mle``."""
    rows = [f"{n},{v:.10e}" for n, v in fit.rows]
    rows += [f"lnL,{fit.lnL:.10e}", f"n_points,{fit.n_points}",
             f"n_params,{fit.n_params}", f"BIC,{fit.bic:.10e}",
             f"AIC,{fit.aic:.10e}"]
    rows += [f"# {note}" for note in fit.notes]
    return _write_csv(product_path(outdir, target, mode, name, "csv"),
                      "Parameter,MLE", rows, log)


def export_mle_compare(outdir, target, cmp, *, mode="lineph_mle", log=None):
    """A ``--mle`` comparison, one ``quantity,value`` row each: round vs
    oblate (:func:`turin.mle.compare`, ``lineph_mle``) or LinEph vs TTV
    (:func:`turin.mle.compare_ttv`, ``ttv_mle``)."""
    rows = [f"{k},{v:.10e}" if isinstance(v, float) else f"{k},{int(v)}"
            for k, v in cmp.items()]
    return _write_csv(product_path(outdir, target, mode, "compare", "csv"),
                      "quantity,value", rows, log)


def export_ttv_skipped(outdir, target, reason, epochs, snrs, *, log=None):
    """Why the TTV fit was skipped (``--TTVsnr``), with each epoch's expected
    single-transit SNR. The reason is a ``#`` line, which readers skip."""
    rows = [f"# {reason}"] + [f"{int(n)},{s:.3f}" for n, s in zip(epochs, snrs)]
    return _write_csv(ttv_skipped_path(outdir, target), "epoch,expected_snr",
                      rows, log)


def ttv_skipped_path(outdir, target):
    return product_path(outdir, target, "ttv", "skipped", "csv")


def export_ttv_times(outdir, target, mode, rows, *, log=None):
    """(viii) Per-epoch transit times and their O-C, with fit diagnostics."""
    out = []
    for r in rows:
        out.append(
            f"{int(r['epoch'])},{r['tmid']:.10e},{r['tmid_err']:.10e},"
            f"{r['ttv_min']:.10e},{r['ttv_err_min']:.10e},"
            f"{r['snr']:.3f},{int(r['npts'])},{r['chi2']:.2f}")
    return _write_csv(product_path(outdir, target, mode, "times", "csv"),
                      "epoch,tmid,tmid_err,ttv_min,ttv_err_min,snr,npts,chi2",
                      out, log)


# -- derived quantities ------------------------------------------------

def derived_b(draws, names, b_prior):
    """The impact parameter for every draw, under the layout's b prior.

    ``beta`` is sampled as a fraction of a k-dependent bound, so recovering
    ``b`` needs to know which bound: getting this wrong would misreport the
    geometry and, through it, the density.
    """
    idx = {n: i for i, n in enumerate(names)}
    return _model.impact_parameter(draws[:, idx["beta"]], draws[:, idx["k"]],
                                   b_prior)


def log10_rho_draws(draws, names, b_prior, *, P_ref=None):
    """log10(rho*) for every draw, from the fitted duration and geometry.

    Uses the same Seager & Mallen-Ornelas inversion the ``circular`` model
    fits with, so the reported density is consistent with the likelihood. For
    a TTV fit the period is not sampled, so ``P_ref`` supplies it.
    """
    idx = {n: i for i, n in enumerate(names)}
    if "dP" in idx:
        period = draws[:, idx["dP"]]
    elif P_ref is not None:
        period = np.full(len(draws), float(P_ref))
    else:
        raise ValueError("a TTV fit needs P_ref to derive log10_rho")
    return _model.log10_rho_from_T14(
        draws[:, idx["T14"]], period, draws[:, idx["k"]],
        derived_b(draws, names, b_prior))


def fit_linear_ephemeris(epochs, times, errors=None):
    """Linear ephemeris through measured transit times, for the O-C reference.

    Least squares weighted by each time's uncertainty, with no clipping.
    hurin clipped at 5x the MAD-scaled scatter so that one chain trapped in
    the wrong timing mode could not tilt the line. The weights do that job
    directly, since a poorly constrained time carries a large error and so
    little weight, whereas the clip ignored the errors and threw out real
    TTVs: on KOI-2686.01 it discarded the best-measured transit (-50 min,
    +/-2.3 min), and the clip-refit loop never settled, alternating between
    clipping and keeping it until the iteration limit.

    Returns ``(P, tau0, chi2)``. ``chi2`` is the weighted sum of squared
    residuals, with ``len(times) - 2`` degrees of freedom: how far the times
    are from linear, given their errors. Without ``errors`` the weights are
    equal and ``chi2`` is in units of the times squared.
    """
    n = np.asarray(epochs, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    if errors is None:
        w = np.ones_like(t)
    else:
        e = np.asarray(errors, dtype=np.float64)
        w = np.where(np.isfinite(e) & (e > 0), 1.0 / np.maximum(e, 1e-300) ** 2,
                     0.0)
    if np.count_nonzero(w) < 2:
        return float("nan"), float("nan"), float("nan")
    A = np.column_stack([np.ones_like(n), n])
    tau0, P = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * t))
    chi2 = float(np.sum(w * (t - (tau0 + P * n)) ** 2))
    return float(P), float(tau0), chi2


# -- resume state ------------------------------------------------------

@dataclass
class ResumeState:
    """What turin needs to continue, or to refuse to.

    The guard fields exist because silently mixing them would produce a
    posterior that is not a posterior for anything: hurin learned this with
    its (b, k) parameterizations, which are not mutually resumable.
    """

    target: str
    mode: str
    turin_version: str
    launch_command: str
    tag: str | None
    # guards: a mismatch against the CLI must refuse, naming the stored value
    b_prior: str
    profile_mode: str
    geometry: str
    sampler: str
    n_chains: int
    ttv_max: float | None
    n_durations: float
    legendre_orders: np.ndarray
    exposure_time: float
    num_resample: int
    # progress
    n_samples_done: int
    done: bool
    #: The likelihood revision these chains were sampled under; see
    #: :data:`turin.MODEL_REV`. Defaulted so a state written before this
    #: field existed reads back as revision 1, which is what it was.
    model_rev: int = 1
    ml_params: dict = field(default_factory=dict)
    #: anvil's own resumable state, when the installed version supports it
    anvil_state_path: str | None = None
    #: last positions in unconstrained space, the fallback restart point
    last_u: np.ndarray | None = None
    #: whether grid-Gibbs moved the epoch times ("on"/"off"). Defaulted to
    #: "off" because every state written before it existed was sampled
    #: without it; LinEph records "off" since it has no epoch times.
    gibbsgrid: str = "off"
    #: how limb darkening was handled ("sampled"/"collapsed"). Defaulted to
    #: "sampled" because every state written before it existed sampled q1, q2.
    #: The two are different targets in different dimensions, so a lineage
    #: can never switch between them.
    ld: str = "sampled"
    #: the limb-darkening law (``--law``). Defaulted to "quadratic" because
    #: every state written before it existed used that law; a lineage can
    #: never switch law (different parameters, different model).
    law: str = "quadratic"
    #: collapsed hybrid limb darkening only: the GHK layout ``(dep, order)``
    #: frozen at the fit's MAP, and the rule's points themselves (not a
    #: seed, so a scipy upgrade cannot change a resumed target). Both are
    #: part of the density; ``None`` for every other fit.
    ghk_layout: tuple | None = None
    ghk_points: np.ndarray | None = None
    #: an oblate planet (``--oblate``). Defaulted to False because every
    #: state written before it existed was round; a lineage can never switch
    #: (two more parameters, a different model).
    oblate: bool = False
    #: the ``--rhostar`` prior, ``(mean, sigma)`` in log10(rho*/kg m^-3), or
    #: ``()`` for none -- the default, so every older state reads "no prior"
    #: and a run with a prior can never continue one without (or vice versa)
    rhostar: tuple = ()
    #: the distinct exposures (days) of a light curve that mixes cadences,
    #: each epoch integrated over its own; ``()`` for a single cadence, which
    #: is what every older state was. See :meth:`check_exposure`.
    exposures: tuple = ()
    #: Gaia: the bands fitted (labels). Decided by the data (a band with too
    #: few points is left out), so checked by :meth:`check_bands`, not a
    #: GUARD; ``()`` for Kepler and TESS, which every older state was.
    bands: tuple = ()
    #: Gaia: the sampled ephemeris box, ``(P_ref, tau0_ref, dP_lo, dP_hi,
    #: dtau0_lo, dtau0_hi)`` in days. Set by the input ephemeris and the data
    #: (:func:`turin.params.gaia_peak_box`), so checked by
    #: :meth:`check_box`; ``()`` for Kepler and TESS, and for a Gaia state
    #: written before the box was the seeded peak's (0.1.102's +-0.1 d).
    box: tuple = ()
    #: whether the chains were sampled in a trained flow's coordinates
    #: (``--flow``, LinEph). Defaulted to False because every state written
    #: before it existed was not; the flow itself is the lineage's
    #: ``{target}_lineph_flow.npz``, and a resume needs that same flow.
    flow: bool = False
    #: ``--flow`` was asked for but the flow trained too poorly to use, so
    #: this lineage was sampled without it; a resume with ``--flow``
    #: continues it that way rather than refusing.
    flow_refused: bool = False
    #: ``--fathom``: u held elome's fathom coordinates in k's, beta's and
    #: T14's columns. False for every state written before it existed.
    fathom: bool = False

    def check_box(self, box):
        """Refuse to continue a Gaia lineage sampled in a different
        ephemeris box: a different ``--period``/``--t0``/``--T14``, or a
        state from before the box was the seeded peak's."""
        stored = tuple(float(x) for x in self.box)
        box = tuple(float(x) for x in box)
        same = len(stored) == len(box) and all(
            abs(a - b) <= 1e-12 * max(abs(a), abs(b), 1.0)
            for a, b in zip(stored, box))
        if not same:
            raise SystemExit(
                f"{self.target} {self.mode}: this run sampled the ephemeris "
                f"box {stored or 'of turin <= 0.1.102 (+-0.1 d)'}, but the "
                f"inputs now give {box}; use --fresh to start over")

    def check_bands(self, bands):
        """Refuse to continue a Gaia lineage whose fitted bands differ from
        the light curve's now (a different parameter vector)."""
        if tuple(self.bands) != tuple(bands):
            raise SystemExit(
                f"{self.target} {self.mode}: this run fitted the bands "
                f"{tuple(self.bands)}, but the light curve now gives "
                f"{tuple(bands)}; use --fresh to start over")

    #: ``flow`` before ``sampler``: --flow changes the sampler too, and the
    #: flow is the choice the user made
    GUARDS = ("b_prior", "profile_mode", "geometry", "flow", "fathom",
              "sampler", "ttv_max", "gibbsgrid", "ld", "law", "oblate",
              "rhostar")

    def check_model_rev(self, log=None):
        """Refuse to continue chains sampled under an older likelihood.

        The guards above catch the *user* asking for a different model. This
        catches the model changing underneath an unchanged command line --
        a correction landing between one run and the next.

        One exception, following hurin: a **finished LinEph** state is never
        continued, and is only read for the maximum-likelihood shapes that
        seed the TTV template sweep. Approximate shapes from a slightly older
        likelihood are fine for an initialization, so it passes with a note.
        """
        from . import MODEL_REV

        if self.model_rev == MODEL_REV:
            return
        if self.mode == "lineph" and self.done:
            if log:
                log(f"  note: this {self.mode} state predates model revision "
                    f"{MODEL_REV} (it is rev {self.model_rev}), but it is "
                    "complete and only seeds the TTV initialization, so it is "
                    "used as-is")
            return
        raise SystemExit(
            f"{self.target} {self.mode}: these chains were sampled under "
            f"likelihood revision {self.model_rev}, but this turin is "
            f"revision {MODEL_REV} -- the log-density has changed since, so "
            "the chains cannot be continued. Re-run with --fresh.")

    def check_exposure(self, exposure_time, exposures=()):
        """Refuse chains sampled with a different exposure model.

        Not a command-line choice, so it is not in :data:`GUARDS`: the data
        decide it. A state records the single exposure it used and, for a
        light curve that mixes cadences, the exposure of each kind of epoch;
        a lineage fitted before turin integrated every epoch over its own
        exposure read as one cadence and cannot be continued as mixed.
        """
        stored = tuple(getattr(self, "exposures", ()))
        same = (len(stored) == len(exposures) and all(
            abs(a - b) <= 1e-9 * max(abs(a), 1e-300)
            for a, b in zip(stored, exposures)))
        if same and not exposures:
            same = abs(self.exposure_time - exposure_time) <= (
                1e-9 * max(abs(exposure_time), 1e-300))
        if not same:
            def show(e, one):
                return (", ".join(f"{x * 1440:.3g}" for x in e) if e
                        else f"{one * 1440:.3g}") + " min"
            raise SystemExit(
                f"{self.target} {self.mode}: this run integrated exposures of "
                f"{show(stored, self.exposure_time)}, but the light curve now "
                f"gives {show(exposures, exposure_time)} (each epoch is "
                "integrated over its own cadence since turin 0.1.86). The "
                "likelihood differs, so the chains cannot be continued. "
                "Re-run with --fresh.")

    def check(self, **cli):
        """Raise if the CLI disagrees with this state on any guarded field."""
        for name in self.GUARDS:
            if name not in cli or cli[name] is None:
                continue
            stored, given = getattr(self, name), cli[name]
            if isinstance(stored, float) or isinstance(given, float):
                same = (stored is not None and given is not None
                        and abs(float(stored) - float(given)) < 1e-12)
            else:
                same = stored == given
            if not same:
                flag = f"--{name.replace('_', '-')}"
                if isinstance(stored, bool):
                    use = flag if stored else f"no {flag}"
                elif isinstance(stored, tuple):
                    use = (f"{flag}={','.join(f'{x:g}' for x in stored)}"
                           if stored else f"no {flag}")
                else:
                    use = f"{flag}={stored!r}"
                raise SystemExit(
                    f"{self.target} {self.mode}: this run was made with "
                    f"{name}={stored!r}, but you asked for {given!r}. "
                    f"Use {use} to extend it, or --fresh to start over.")


def resume_path(outdir, target, mode):
    return product_path(outdir, target, mode, "resume", "pkl")


def save_resume(outdir, target, mode, state, *, log=None):
    path = resume_path(outdir, target, mode)
    with open(path, "wb") as fh:
        pickle.dump(state, fh)
    if log:
        log(f"    wrote {os.path.basename(path)}")
    return path


def load_resume(outdir, target, mode):
    """Load resume state, or ``None`` if this lineage has not run yet."""
    path = resume_path(outdir, target, mode)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception:
        return None


#: Extensions turin writes, longest first so ".csv.tar.gz" wins over ".csv".
_PRODUCT_EXTS = (".csv.tar.gz", ".csv", ".pdf", ".pkl", ".npz")


def _product_stem(filename, prefix):
    """``summary`` or ``summary.r2`` for one of our products, else ``None``.

    Only the part after ``{target}_{mode}_`` is inspected: the target name
    itself contains a dot (``KOI-1.01``), so testing the whole filename for a
    tag separator matches every untagged product too.
    """
    if not filename.startswith(prefix):
        return None
    rest = filename[len(prefix):]
    for ext in _PRODUCT_EXTS:
        if rest.endswith(ext):
            return rest[: -len(ext)]
    return None


def clear_products(outdir, target, mode=None, *, mle=False):
    """Remove this lineage's products, for --fresh.

    A differently tagged run is an independent lineage and is left alone,
    and so is the other family: ``--mle`` products (``{target}_{mode}_mle_*``)
    are cleared only with ``mle=True``, and then nothing else is. Both share
    the ``{target}_{mode}_`` prefix, which until 0.1.80 let ``--fresh
    --mle`` delete an MCMC lineage and an MCMC ``--fresh`` the MLE fit.
    """
    removed = []
    if not os.path.isdir(outdir):
        return removed
    for m in ((mode,) if mode else ("lineph", "ttv")):
        prefix = f"{target}_{m}_"
        for fn in sorted(os.listdir(outdir)):
            stem = _product_stem(fn, prefix)
            if stem is None or stem.startswith("mle_") != mle:
                continue
            if _RUN_TAG:
                if not stem.endswith(f".{_RUN_TAG}"):
                    continue
            elif "." in stem:          # a tagged product, not ours
                continue
            os.remove(os.path.join(outdir, fn))
            removed.append(fn)
    return removed
