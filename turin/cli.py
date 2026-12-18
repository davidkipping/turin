"""The kwargs command line: ``turin --KOI-448.02``.

hurin's grammar, kept deliberately: the target *is* a flag, everything is
``--name`` or ``--name=value``, parsing is a regex scan of ``argv`` rather than
argparse, and an unrecognized flag is rejected with a "did you mean" hint
instead of being ignored. The point is that a typo in a long batch command
fails immediately rather than silently changing the fit.

Flags new in turin are the ones that expose choices hurin did not have: the
sampler, the profile form, and the two model conventions where hurin's was
either an approximation or a mistake (see ``docs/hurin-differences.md``).
"""

from __future__ import annotations

import copy
import difflib
import math
import os
import re
import sys
from dataclasses import dataclass, field

from . import __version__
from .model import B_PRIORS, GEOMETRIES, LAWS
from .params import LD_MODES
from .profile import PROFILE_MODES

#: ``--PL`` accepts any solve mode, or "auto" to measure and choose.
PL_CHOICES = ("auto",) + tuple(PROFILE_MODES)

TARGET_RE = re.compile(r"^--(KOI-\d+\.\d+|TOI-\d+\.\d+|GAIA(?:DR\d+)?-\d+)$",
                       re.IGNORECASE)
MODES = ("lineph", "ttv")
SAMPLERS = ("chees", "ensemble")
GIBBSGRID = ("on", "off")
LD_CHOICES = tuple(LD_MODES)
LAW_CHOICES = tuple(LAWS)

_BOOL_FLAGS = {
    "--version": "show_version",
    "--help": "show_help",
    "-h": "show_help",
    "--clear-cache": "clear_cache",
    "--fresh": "fresh",
    "--extend1": "extend1",
    "--extend2": "extend2",
    "--nongrazing": "nongrazing",
    "--sc": "sc_override",
    "--no-strict-precision": "no_strict_precision",
    "--capabilities": "show_capabilities",
    "--replot": "replot",
    "--oblate": "oblate",
    "--mle": "mle",
    "--flow": "flow",
    "--fathom": "fathom",
    "--nofathom": "no_fathom",
}
_VALUE_FLAGS = {
    "--chains": "chains",
    "--bprior": "b_prior",
    "--TTVmax": "ttv_max_min",
    "--TTVsnr": "ttv_snr_min",
    "--SNRgate": "snr_gate",
    "--tag": "tag",
    "--sampler": "sampler",
    "--PL": "profile_mode",
    "--geometry": "geometry",
    "--warmup": "warmup",
    "--samples": "samples",
    "--max-samples": "max_samples",
    "--modes": "modes_raw",
    "--cache-dir": "cache_dir",
    "--outdir": "outdir",
    "--leapfrog": "max_leapfrog",
    "--seed": "seed",
    "--gibbsgrid": "gibbsgrid",
    "--ld": "ld",
    "--law": "law",
    "--rhostar": "rhostar",
    "--period": "period",
    "--t0": "t0",
    "--T14": "T14_hours",
    "--depth": "depth_ppm",
    "--lcfile": "lcfile",
}
#: The flags that carry a Gaia candidate's ephemeris (no archive has one).
GAIA_EPHEMERIS = (("--period", "period"), ("--t0", "t0"),
                  ("--T14", "T14_hours"), ("--depth", "depth_ppm"))

USAGE = f"""turin {__version__} — GPU transit fitting for Kepler, TESS and Gaia

usage: turin --KOI-448.02 [options]
       turin --TOI-406.01 [options]
       turin --GaiaDR3-<source_id> --period=P --t0=T0 --T14=H --depth=D [options]

  --fresh                 ignore existing resume state for this lineage
  --extend1 / --extend2   extend the LinEph / TTV fit by one round
  --modes=lineph,ttv      which fits to run (default both)
  --tag=NAME              namespace this run into its own resume lineage
  --replot                redraw a finished fit's figures and ttv_times.csv
                          from its saved products, without sampling (for
                          figures made by an older turin)

  --chains=N              sampling chains (default 512, raised to 4*dim)
  --sampler=chees|ensemble  gradient-based (default) or gradient-free; the
                          LinEph fit runs the ensemble in fathom coordinates
                          unless --sampler=chees is given (see --fathom)
  --warmup=N              warmup iterations (default 800)
  --samples=N --max-samples=N
  --leapfrog=N            ChEES trajectory cap (default 128)
  --gibbsgrid=on|off      TTV fits: redraw every transit time from its exact
                          grid conditional between ChEES segments, so chains
                          move between timing modes (default on). off gives
                          independent ChEES chains only. Gaia fits: the
                          same for the period and epoch, within the seeded
                          peak's box, then differential-evolution steps
                          on the period, epoch and transit shape
  --seed=N                random seed, a non-negative integer (default 0)
  --flow                  LinEph fit only: sample in the coordinates of a
                          normalizing flow (anvil.flow) trained for this fit
                          from the prior, with the ensemble kernel (--chains
                          walkers). For curved (b, k, rho*) degeneracies;
                          on Kepler/TESS LinEph fits it matched the default
                          posterior in ~4-10 min. If the flow trains poorly
                          (importance efficiency < 0.05) the fit falls back
                          to the default sampler. The TTV fit is unchanged
                          (--sampler and grid-Gibbs as usual): on TTV the
                          flow missed rare timing modes and failed from ~40
                          dimensions. Not with --oblate, --ld=collapsed,
                          --mle or Gaia targets (not measured there)
  --fathom / --nofathom   the LinEph fit samples elome's fathom coordinates
                          (log depth, chord, log T14) in place of k, beta,
                          T14, with the Jacobian that keeps turin's prior
                          and products exactly, always with the ensemble
                          (--chains walkers, stretch + DE moves): elome
                          built them for ensemble samplers, not HMC.
                          **On by default** (0.1.112) wherever it can run;
                          off by itself with --flow, --sampler=chees,
                          --oblate, --ld=collapsed, --bprior=box,
                          --geometry=chord, --mle or Gaia targets, and a
                          resumed fit keeps the coordinates it started in.
                          --fathom insists (and refuses those
                          combinations); --nofathom gives the old default
                          (ChEES in k, beta, T14). The TTV fit is unchanged

  --bprior=transiting|nongrazing|box   (b, k) prior (default transiting)
  --nongrazing            alias for --bprior=nongrazing
  --TTVmax=MINUTES        declared TTV amplitude; sets the timing priors
  --TTVsnr=X              skip the TTV fit when the median expected SNR of
                          a single transit is below X (default 3): its
                          times would be little more than their priors.
                          Computed from the LinEph best fit over epochs
                          with data in transit; 0 skips this test only.
                          A TTV fit also needs at least 3 epochs with data
                          in transit (not an option): fewer, and it is
                          skipped
  --PL=auto|exact|hybrid|ratio
                          how the profile likelihood solves for the baseline
                          coefficients. The default, auto, measures all three
                          on this target -- precision against a float64
                          reference over the posterior's own width, then
                          speed -- and picks the fastest that is no less
                          precise than exact. Takes a few seconds and is
                          recorded in the products. Naming a mode skips it:
                          exact is the true flux-space profile, ratio is
                          hurin's O(transit depth) form, hybrid refines
                          ratio's static factorization back to exact
  --ld=sampled|collapsed  limb darkening. sampled (the default, except
                          collapsed under --oblate) samples the
                          law's q's (q1, q2; q1..q4 for hybrid4) with
                          everything else. collapsed integrates the limb
                          darkening out of the log-density and draws the
                          q's afterwards from their exact conditional
                          (collapsed Gibbs): same posterior, two (four)
                          fewer sampled dimensions. Quadratic: ~2.2x the
                          per-evaluation memory; hybrid4: 3.7-8.7x the
                          wall time on Kepler targets. LinEph only
                          (--modes=lineph); needs --PL=exact or auto
                          (auto resolves to exact) and circular geometry
  --law=quadratic|hybrid4 limb-darkening law. quadratic (default) samples
                          Kipping's q1, q2. hybrid4 is elome's four-weight
                          rational law (LDhybrid v1.0; SquishierPlanet
                          measures a worst-case light-curve error of 1.0 ppm
                          on PHOENIX J-band stars, against 65 for quadratic),
                          sampled through q1..q4 in the unit cube, mapped
                          uniformly onto its curvature simplex (elome >= 0.17,
                          LDhybrid's q: q1 = depth^4); the weights w1..w4, on
                          the curvature basis, are reported as
                          derived. Needs circular geometry. With
                          --ld=collapsed (LinEph only) the four weights are
                          integrated out, as for the quadratic law
  --oblate                an oblate planet: projected flattening f and
                          long-axis sky angle theta, sampled as
                          fc, fs = sqrt(f) (cos 2theta, sin 2theta), uniform
                          in f on [0, 0.6] and in theta; f, theta (degrees)
                          and the semi-axes A, B are reported, k is the
                          area-equivalent radius and T14 that circle's
                          duration. Needs --law=hybrid4, --modes=lineph
                          (TTV too under --mle) and circular geometry;
                          implies --ld=collapsed unless
                          --ld=sampled is given. The oblate kernel costs
                          ~40-85x a round one
  --rhostar=MEAN,SIGMA    Gaussian prior on log10(rho*/kg m^-3), the unit
                          of the logrho product (the Sun is 3.149), through
                          the fitted a/R*: rho* = 3 pi (a/R*)^3 / (G P^2).
                          Any fit mode and law. Under --oblate it suppresses
                          the aligned-oblate-on-a-central-chord mode that
                          mimics a round planet at larger b
  --mle                   maximum likelihood instead of sampling: the
                          likelihood alone (no priors; the parameter boxes
                          and the oblate domain stay), the limb darkening
                          profiled over its simplex; the best fit only, no
                          error bars. LinEph first; then, if the transits
                          pass --SNRgate, TTV from the LinEph best fit, with
                          the two compared (dlnL, dBIC). With --oblate the
                          round model is fitted too and compared, in LinEph
                          and in TTV. Not with --rhostar, --ld, --extend*,
                          --replot, --PL=ratio or hybrid, or
                          --geometry=chord
  --SNRgate=X             --mle only: fit TTVs only when the median expected
                          SNR of a single transit, at the LinEph best fit,
                          is at least X (default 5; stricter than --TTVsnr,
                          since a weak epoch's best time means little);
                          below it the run stops after LinEph. 0 always fits
  --geometry=circular|chord   true circular orbit (default) or hurin's chord

  --period=DAYS --t0=T0 --T14=HOURS --depth=PPM
                          Gaia targets only, all four required: the
                          candidate's ephemeris from the search that found
                          it (no archive has one). t0 is in Gaia time,
                          BJD(TCB) - 2455197.5. The fit samples a small box
                          about the period given and stays on that period's
                          peak; to fit another alias, run again with it
  --lcfile=PATH           Gaia targets only: read the photometry from a CSV
                          (columns time [Gaia time], flux, flux_err, and
                          optionally band = G|BP|RP) instead of the archive;
                          the route for DR4 until turin has its reader

  --sc                    prefer short cadence
  --cache-dir=PATH --outdir=PATH
  --clear-cache           delete cached light curves and exit
  --capabilities          report what the installed anvil/elome can do
  --version --help

Exit codes: 0 every fit converged; 3 finished, but a fit stopped at the
draw cap unconverged (its products say so on line 2); anything else is an
error.

Against hurin >= 0.1.68 the orbit model is the only model difference:
--geometry=chord --PL=ratio reproduces hurin. See docs/hurin-differences.md.
"""


@dataclass
class Args:
    target: str | None = None
    show_version: bool = False
    show_help: bool = False
    show_capabilities: bool = False
    replot: bool = False
    clear_cache: bool = False
    fresh: bool = False
    extend1: bool = False
    extend2: bool = False
    nongrazing: bool = False
    sc_override: bool = False
    no_strict_precision: bool = False
    chains: int = 512
    b_prior: str = "transiting"
    ttv_max_min: float | None = None
    ttv_snr_min: float = 3.0
    #: --SNRgate: the --mle TTV gate; None until given (5 under --mle,
    #: refused without it)
    snr_gate: float | None = None
    tag: str | None = None
    sampler: str = "chees"
    profile_mode: str = "auto"
    geometry: str = "circular"
    warmup: int = 800
    samples: int = 300
    max_samples: int = 16384
    max_leapfrog: int = 128
    seed: int = 0
    gibbsgrid: str = "on"
    #: None until resolved (:func:`resolve_ld`): "collapsed" under --oblate,
    #: "sampled" otherwise
    ld: str | None = None
    law: str = "quadratic"
    oblate: bool = False
    #: --mle: a maximum-likelihood fit instead of sampling (turin.mle)
    mle: bool = False
    #: --flow: the LinEph fit samples in a trained flow's coordinates
    flow: bool = False
    #: the LinEph fit samples elome's fathom coordinates: True (--fathom,
    #: insisted on), False (--nofathom) or None (the default: on wherever
    #: :func:`fathom_auto` allows, or as a resumed lineage was started)
    fathom: bool | None = None
    no_fathom: bool = False
    #: Gaussian prior on log10(rho*/kg m^-3): (mean, sigma), or None
    rhostar: tuple | None = None
    modes: tuple = MODES
    cache_dir: str | None = None
    outdir: str | None = None
    #: a Gaia candidate's ephemeris (--period days, --t0 Gaia time, --T14
    #: hours, --depth ppm), and --lcfile; None unless given
    period: float | None = None
    t0: float | None = None
    T14_hours: float | None = None
    depth_ppm: float | None = None
    lcfile: str | None = None
    #: whether --modes was given (a Gaia target's default is LinEph alone)
    modes_given: bool = False
    #: whether --sampler was given (an explicit --sampler=chees turns the
    #: default --fathom off)
    sampler_given: bool = False

    @property
    def ttv_max_days(self):
        return (None if self.ttv_max_min is None
                else float(self.ttv_max_min) / 1440.0)


def _fail(msg, hint_from=None, vocabulary=()):
    if hint_from:
        close = difflib.get_close_matches(hint_from, list(vocabulary), n=1,
                                         cutoff=0.5)
        if close:
            msg += f"  Did you mean {close[0]}?"
    raise SystemExit(f"turin: {msg}\n\nRun 'turin --help' for usage.")


def _choice(name, value, allowed):
    if value not in allowed:
        _fail(f"--{name}={value!r} is not one of {', '.join(allowed)}",
              value, allowed)
    return value


def parse_args(argv=None):
    """Parse ``argv`` into :class:`Args`, rejecting anything unrecognized."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = Args()
    vocabulary = (list(_BOOL_FLAGS) + [f"{k}=" for k in _VALUE_FLAGS]
                  + ["--KOI-<n>.<nn>", "--TOI-<n>.<nn>",
                     "--GaiaDR3-<source_id>"])

    for token in argv:
        m = TARGET_RE.match(token)
        if m:
            name = _target_name(m.group(1))
            if args.target:
                _fail(f"more than one target given ({args.target} and "
                      f"{name})")
            args.target = name
            continue
        if token in _BOOL_FLAGS:
            setattr(args, _BOOL_FLAGS[token], True)
            continue
        if "=" in token:
            key, _, value = token.partition("=")
            if key in _VALUE_FLAGS:
                _assign(args, _VALUE_FLAGS[key], key, value)
                args.modes_given |= key == "--modes"
                args.sampler_given |= key == "--sampler"
                continue
        _fail(f"unrecognized argument {token!r}", token, vocabulary)

    if args.nongrazing:
        args.b_prior = "nongrazing"
    if args.no_fathom:
        if args.fathom:
            _fail("--fathom and --nofathom contradict each other")
        args.fathom = False
    if is_gaia_target(args.target) and not args.modes_given:
        args.modes = ("lineph",)
    if args.mle and args.ld is not None:
        _fail(f"--mle profiles the limb darkening over its simplex; "
              f"--ld={args.ld} does not apply to it")
    if args.snr_gate is not None and not args.mle:
        _fail("--SNRgate is the --mle TTV gate; a sampled fit's is --TTVsnr")
    _choice("bprior", args.b_prior, B_PRIORS)
    _choice("sampler", args.sampler, SAMPLERS)
    _choice("PL", args.profile_mode, PL_CHOICES)
    _choice("geometry", args.geometry, GEOMETRIES)
    _choice("gibbsgrid", args.gibbsgrid, GIBBSGRID)
    resolve_ld(args)
    _choice("ld", args.ld, LD_CHOICES)
    _choice("law", args.law, LAW_CHOICES)
    for mode in args.modes:
        _choice("modes", mode, MODES)
    problem = (gaia_problem(args) or mle_problem(args) or oblate_problem(args)
               or law_problem(args) or collapsed_ld_problem(args)
               or flow_problem(args) or fathom_problem(args))
    if problem:
        _fail(problem)
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        _fail(f"--tag={args.tag!r} must match [A-Za-z0-9_-]+")
    return args


def _target_name(token):
    """The canonical spelling of a target token: ``KOI-448.02``,
    ``TOI-406.01``, ``GaiaDR3-<source_id>``."""
    if token.upper().startswith("GAIA"):
        m = re.fullmatch(r"GAIA(DR\d+)?-(\d+)", token.upper())
        if not m.group(1):
            _fail(f"--{token} needs its Gaia release: --GaiaDR3-{m.group(2)}")
        return f"Gaia{m.group(1)}-{m.group(2)}"
    return token.upper()


def is_gaia_target(target):
    """Whether ``target`` (canonical spelling) is a Gaia source."""
    return bool(target) and str(target).startswith("Gaia")


def gaia_problem(args):
    """Why this combination cannot run, given the target's survey, or None.

    A Gaia target needs its ephemeris on the command line, and fits LinEph
    only: with ~1 point per transit there is no per-transit time to measure.
    The ephemeris and --lcfile flags belong to Gaia targets alone (KOI and
    TOI ephemerides and light curves come from the archives). Checked here
    and again by the pipeline.
    """
    target = getattr(args, "target", None)
    if not target:
        return None
    given = [flag for flag, name in GAIA_EPHEMERIS
             if getattr(args, name, None) is not None]
    if getattr(args, "lcfile", None):
        given.append("--lcfile")
    if not is_gaia_target(target):
        if given:
            return (f"{', '.join(given)}: Gaia targets only; {target}'s "
                    "ephemeris and light curve come from the archives")
        return None
    from .data.gaia import ARCHIVE_RELEASES, RELEASES, parse_target

    release = parse_target(target)["release"]
    if release not in RELEASES:
        return f"{target}: turin knows Gaia {', '.join(RELEASES)}"
    if release not in ARCHIVE_RELEASES and not getattr(args, "lcfile", None):
        return (f"{target}: turin has no archive reader for Gaia {release} "
                "yet; pass its photometry with --lcfile=PATH")
    missing = [flag for flag, name in GAIA_EPHEMERIS
               if getattr(args, name, None) is None]
    if missing:
        return (f"{target} needs its candidate ephemeris: "
                f"{' '.join(f'{m}=' for m in missing)} (--t0 in Gaia time, "
                "BJD(TCB) - 2455197.5; --T14 in hours; --depth in ppm)")
    if tuple(args.modes) != ("lineph",):
        return ("Gaia targets fit LinEph only (--modes=lineph): with about "
                "one point per transit there is no per-transit time to fit")
    for flag, name in (("--mle", "mle"), ("--oblate", "oblate"),
                       ("--sc", "sc_override"), ("--replot", "replot")):
        if getattr(args, name, False):
            return f"{flag} is not available for Gaia targets"
    if getattr(args, "ld", None) == "collapsed":
        return "--ld=collapsed is not available for Gaia targets"
    if args.geometry != "circular":
        return ("Gaia targets need --geometry=circular: each band is "
                "integrated over its own exposure on the tau kernel")
    if args.profile_mode in ("ratio", "hybrid"):
        return (f"Gaia targets need --PL=exact (or auto), not "
                f"--PL={args.profile_mode}: each band's baseline is solved "
                "exactly over the whole light curve")
    if getattr(args, "ttv_max_min", None) is not None:
        return "--TTVmax is for TTV fits; Gaia targets fit LinEph only"
    return None


def resolve_ld(args):
    """Settle ``args.ld`` if it was not given: ``collapsed`` under
    ``--oblate`` (SquishierPlanet: the GHK overhead is ~5% of an oblate
    evaluation, and on their hardest oblate geometry only collapsed chains
    converged), ``sampled`` otherwise. Idempotent; the pipeline calls it too,
    for code that builds ``Args`` without :func:`parse_args`."""
    if getattr(args, "ld", None) is None:
        args.ld = "collapsed" if getattr(args, "oblate", False) else "sampled"
    return args.ld


def mle_problem(args):
    """Why ``--mle`` cannot run in this combination, or None."""
    if not getattr(args, "mle", False):
        return None
    if "lineph" not in args.modes:
        return ("--mle needs --modes to include lineph: the TTV fit starts "
                "from the LinEph best fit, and its SNR gate is computed "
                "there")
    if getattr(args, "rhostar", None):
        return ("--mle maximises the likelihood alone, and --rhostar is a "
                "prior; drop one")
    if args.geometry != "circular":
        return ("--mle needs --geometry=circular: its limb darkening is "
                "profiled through elome's ld_basis, which exists only on "
                "the tau kernel")
    if args.profile_mode in ("ratio", "hybrid"):
        return (f"--mle needs --PL=exact (or auto), not "
                f"--PL={args.profile_mode}: the profiled limb darkening's "
                f"gradient comes from the envelope theorem, which needs the "
                f"exact flux-space baseline")
    for flag, name in (("--extend1", "extend1"), ("--extend2", "extend2"),
                       ("--replot", "replot")):
        if getattr(args, name, False):
            return (f"{flag} continues a sampled lineage; --mle has none "
                    f"(it writes its own {{target}}_lineph_mle_* products)")
    return None


def oblate_problem(args):
    """Why ``--oblate`` cannot run in this combination, or None."""
    if not getattr(args, "oblate", False):
        return None
    law = getattr(args, "law", "quadratic")
    if law != "hybrid4":
        return (f"--oblate needs --law=hybrid4, not --law={law}: the "
                "quadratic law has no elementary light curve for an ellipse "
                "(its linear term needs elliptic integrals), and elome's "
                "oblate kernel takes the hybrid laws only")
    if "ttv" in args.modes and not getattr(args, "mle", False):
        return ("--oblate is LinEph-only when sampling: pass --modes=lineph "
                "(--mle also fits TTV). A sampled TTV fit would pay the "
                "oblate kernel (~40-85x) on every grid-Gibbs sweep, and "
                "oblateness is a shape property that LinEph measures from "
                "every epoch together")
    if args.geometry != "circular":
        return ("--oblate needs --geometry=circular: elome's oblate kernel "
                "is on its tau route")
    return None


def flow_problem(args):
    """Why ``--flow`` cannot run in this combination, or None.

    The flow was measured (2026-11-21/22, anvil 0.13.2) on quadratic,
    sampled-LD, round LinEph fits of Kepler and TESS targets only; the
    combinations below were not measured, or cannot work. Checked here and
    again by the pipeline.
    """
    if not getattr(args, "flow", False):
        return None
    if getattr(args, "mle", False):
        return "--flow is a sampler option; --mle does not sample"
    if is_gaia_target(getattr(args, "target", None)):
        return ("--flow is not available for Gaia targets: their LinEph fit "
                "moves the period and epoch with grid-Gibbs and "
                "differential-evolution steps, which act in the target's "
                "coordinates, not the flow's")
    if "lineph" not in args.modes:
        return ("--flow applies to the LinEph fit only, and --modes leaves "
                "it out")
    if getattr(args, "oblate", False):
        return "--flow has not been measured on --oblate fits"
    if getattr(args, "ld", "sampled") == "collapsed":
        return "--flow has not been measured with --ld=collapsed"
    return None


def fathom_problem(args):
    """Why ``--fathom`` cannot run in this combination, or None. Checked
    here and again by the pipeline."""
    if getattr(args, "fathom", None) is not True:
        return None
    if getattr(args, "mle", False):
        return "--fathom is a sampling coordinate system; --mle does not sample"
    if is_gaia_target(getattr(args, "target", None)):
        return ("--fathom is not available for Gaia targets: their LinEph "
                "moves act in the default coordinates")
    if "lineph" not in args.modes:
        return ("--fathom applies to the LinEph fit only, and --modes leaves "
                "it out")
    if getattr(args, "oblate", False):
        return "--fathom is for round planets; elome's map has no oblateness"
    if getattr(args, "ld", "sampled") == "collapsed":
        return ("--fathom needs sampled limb darkening: the depth coordinate "
                "depends on it, so it cannot be integrated out")
    if getattr(args, "b_prior", "transiting") == "box":
        return ("--fathom covers transiting chords only, and --bprior=box "
                "reaches b = 2")
    if getattr(args, "geometry", "circular") != "circular":
        return "--fathom needs --geometry=circular (elome's circular orbit)"
    return None


def fathom_auto(args):
    """Whether the default (``fathom=None``) samples a fresh LinEph fit in
    fathom coordinates: wherever ``--fathom`` could run, unless the user
    chose something it replaces (``--flow``, which in fathom coordinates
    trained worse, or an explicit ``--sampler=chees``)."""
    if getattr(args, "flow", False):
        return False
    if (getattr(args, "sampler_given", False)
            and getattr(args, "sampler", "chees") != "ensemble"):
        return False
    probe = copy.copy(args)
    probe.fathom = True
    probe.modes = ("lineph",)
    return fathom_problem(probe) is None


def law_problem(args):
    """Why this combination cannot run with a non-quadratic ``--law``, or
    None. Checked here and again by the pipeline, as
    :func:`collapsed_ld_problem` is."""
    law = getattr(args, "law", "quadratic")
    if law == "quadratic":
        return None
    if args.geometry != "circular":
        return (f"--law={law} needs --geometry=circular: chord is for hurin "
                "parity, and hurin has only the quadratic law; the hybrid "
                "laws run on elome's tau kernel")
    return None


def collapsed_ld_problem(args):
    """Why this combination cannot run with ``--ld=collapsed``, or None.

    Checked here and again by the pipeline (a resumed lineage, or code that
    builds ``Args`` directly, never passes through :func:`parse_args`).
    """
    if getattr(args, "ld", "sampled") != "collapsed":
        return None
    if getattr(args, "mle", False):
        # --mle profiles the limb darkening whatever args.ld says (--oblate
        # set it to collapsed); its own refusals are mle_problem's
        return None
    if args.profile_mode in ("ratio", "hybrid"):
        return (f"--ld=collapsed needs --PL=exact (or auto), not "
                f"--PL={args.profile_mode}: the omega gradient and Hessian "
                f"come from the envelope theorem, which holds only when the "
                f"baseline is the exact flux-space minimiser, so {args.profile_mode} "
                f"would be wrong rather than merely untested")
    if "ttv" in args.modes:
        return ("--ld=collapsed is LinEph-only: pass --modes=lineph. A shared "
                "limb darkening couples every epoch, which breaks the "
                "per-epoch factorisation the TTV fit's grid-Gibbs relies on")
    if args.geometry != "circular":
        return ("--ld=collapsed needs --geometry=circular: it uses "
                "elome's ld_basis, which exists only on the tau kernel")
    return None


def _assign(args, field_name, flag, raw):
    ints = {"chains", "warmup", "samples", "max_samples", "max_leapfrog",
            "seed"}
    # every integer flag must be positive except --seed, whose default is 0
    least = 0 if field_name == "seed" else 1
    try:
        if field_name in ints:
            value = int(raw)
            if value < least:
                raise ValueError
        elif field_name == "ttv_max_min":
            value = float(raw)
            if value <= 0:
                raise ValueError
        elif field_name in ("period", "T14_hours", "depth_ppm"):
            value = float(raw)
            if not (math.isfinite(value) and value > 0):
                raise ValueError
        elif field_name == "t0":
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError
        elif field_name in ("ttv_snr_min", "snr_gate"):
            value = float(raw)
            if not value >= 0:
                raise ValueError
        elif field_name == "rhostar":
            parts = raw.split(",")
            if len(parts) != 2:
                raise ValueError
            value = (float(parts[0]), float(parts[1]))
            if not (math.isfinite(value[0]) and value[1] > 0):
                raise ValueError
        elif field_name == "modes_raw":
            value = tuple(m.strip() for m in raw.split(",") if m.strip())
            if not value:
                raise ValueError
            args.modes = value
            return
        else:
            value = raw
            if not value:
                raise ValueError
    except ValueError:
        if field_name == "rhostar":
            _fail(f"{flag} needs MEAN,SIGMA in log10(rho*/kg m^-3), sigma "
                  f"> 0 (the Sun is 3.149), got {raw!r}")
        if field_name == "t0":
            _fail(f"{flag} needs a finite time in Gaia time "
                  f"(BJD(TCB) - 2455197.5), got {raw!r}")
        nonneg = least == 0 or field_name in ("ttv_snr_min", "snr_gate")
        _fail(f"{flag} needs a {'non-negative' if nonneg else 'positive'} "
              f"{'integer' if field_name in ints else 'value'}, got {raw!r}")
    setattr(args, field_name, value)


def main(argv=None):
    args = parse_args(argv)

    if args.show_help:
        print(USAGE)
        return 0
    if args.show_version:
        print(f"turin {__version__}")
        return 0
    if args.show_capabilities:
        from . import capabilities

        print(f"turin {__version__} — external package capabilities")
        print(capabilities.detect().summary())
        return 0

    from .data import lightcurve

    if args.cache_dir:
        lightcurve.set_cache_dir(args.cache_dir)
    if args.clear_cache:
        n = _clear_cache(lightcurve.CACHE_DIR)
        print(f"turin: removed {n} cached light curve(s) from "
              f"{lightcurve.CACHE_DIR}")
        return 0

    if not args.target:
        _fail("no target given. Use --KOI-448.02, --TOI-406.01 or "
              "--GaiaDR3-<source_id>")

    from . import pipeline

    return pipeline.run(args)


def _clear_cache(cache_dir):
    if not os.path.isdir(cache_dir):
        return 0
    n = 0
    for fn in os.listdir(cache_dir):
        if fn.endswith(".pkl"):
            os.remove(os.path.join(cache_dir, fn))
            n += 1
    return n


if __name__ == "__main__":       # pragma: no cover
    raise SystemExit(main())
