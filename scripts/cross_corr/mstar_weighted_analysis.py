"""mstar_weighted_analysis.py
==========================
Analysis of the mass-weighted galaxy samples: reads
``data/cross_corr_C/mstar_weighted/ck_spectra_*.npz`` (written by
``make_ck_spectra.py`` with ``configs/cross_corr/mstar_weighted_*.yaml``) and
scores the predictions of
``docs/cross_corr/predictions/2026-11-21_mstar_weighted.md``.

For every run, snapshot, base sample (``fid``, ``alt``) and weighting
(unweighted, ``ms23`` = M*^(2/3), ``ms23f10`` = M*^(2/3) + M_min^(2/3),
``mh`` = host FoF mass):

- ``r_raw_gX(k) = P_gX / sqrt(P_gg P_XX)`` with the shot noise **included**
  (the headline statistic; bounded by one), ``X`` in {m, b, e, t};
- ``E(k) = (P_gg - P_gm^2 / P_mm) / S_w``, the stochasticity in units of the
  sample's own Poisson level ``S_w = area / N_eff``;
- ``r_sub_gm(k)``, with ``P_gg - S_w``, and the doubly filtered coefficients
  of formalism Eq. (40), the records' convention;
- ``C(k)`` through the round-two wiring (``round3a_ck_analysis.harmonic_C``)
  and the exact filtered ``C_F = W_F M_F`` and ``r^F`` for DSigma.

Acceptance checks first: the round-two regression flag, the ``fid`` and
``alt`` arrays against the Round 3A files, the weighted Poisson levels, and
the binned-split closure.  Spectra are averaged in 12 log bins per decade
before any ratio is formed.

Figures go to ``figures/<yyyy-mm>/<mm-dd>/`` (git-ignored); the numbers to
``data/cross_corr_C/mstar_weighted/mstar_weighted_analysis.{npz,txt}``.

Usage
-----
    cd scripts/
    python cross_corr/mstar_weighted_analysis.py
"""

import argparse
import io
import sys
import warnings
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append('../src/')
sys.path.append(str(Path(__file__).resolve().parent))

import kernels as kn
import rprofiles as rp
import round3a_lib as lib
import round3a_ck_analysis as cka
from make_calibration_factor import add_convention_t

RUNS = cka.RUNS
COLOURS = cka.COLOURS
SNAPSHOTS = {'z05': {'TNG': 67, 'FLA': 67, 'z': '0.5',
                     'fid': 'LRG-like 5e-4', 'alt': 'BGS-like 1e-3'},
             'z026': {'TNG': 80, 'FLA': 71, 'z': '0.26/0.30',
                      'fid': 'BGS-like 1e-3', 'alt': 'LRG-like 5e-4'}}
BASES = ('fid', 'alt')
#: (label, legend); '' is the unweighted base sample.
WEIGHTINGS = (('', 'unweighted'), ('ms23', r'$M_*^{2/3}$'),
              ('ms23f10', r'$M_*^{2/3}+M_{\min}^{2/3}$'),
              ('mh', r'$M_{\rm host}$'))
WCOLOURS = dict(zip([w for w, _ in WEIGHTINGS],
                    ('0.2', 'tab:blue', 'tab:cyan', 'tab:red')))
K_SET = (1.0, 2.0, 3.5, 5.0, 7.0)          # h/Mpc, as Round 3A
PER_DECADE = 12
R_SET = (1.0, 2.25, 3.5, 6.0)              # arcmin
ROUND3A_RTOL = 1e-12
SHOT_RTOL = 1e-12
CLOSURE_TOL = 5e-3


def sname(base, w):
    """Sample name in the npz: the base, or ``<base>_<weighting>``."""
    return f'{base}_{w}' if w else base


def cell_label(zkey, label):
    """Short run-snapshot label for the tables."""
    return f'{dict(RUNS)[label]} z{SNAPSHOTS[zkey]["z"]}'


# ---------------------------------------------------------------------------
# Loading and acceptance
# ---------------------------------------------------------------------------

def npz_path(npz_dir, zkey, label):
    snap = SNAPSHOTS[zkey]['TNG' if label.startswith('TNG') else 'FLA']
    return Path(npz_dir) / f'ck_spectra_{label}_{snap}_yz.npz'


def load(npz_dir, zkey):
    """Load one snapshot's weighted-sample files, refusing failed regressions.

    Args:
        npz_dir (pathlib.Path): ``data/cross_corr_C/mstar_weighted``.
        zkey (str): ``'z05'`` or ``'z026'``.

    Returns:
        dict: label to npz handle.
    """
    out = {}
    for label, _ in RUNS:
        path = npz_path(npz_dir, zkey, label)
        if not path.exists():
            raise SystemExit(f'Missing {path}; run make_ck_spectra.py first.')
        d = np.load(path, allow_pickle=True)
        lib.require_regression_pass(d, path)
        out[label] = d
    return out


def acceptance(d, ref):
    """The acceptance checks of the predictions file for one file.

    Args:
        d (np.lib.npyio.NpzFile): A weighted-sample ``ck_spectra`` file.
        ref (np.lib.npyio.NpzFile): The Round 3A file of the same run.

    Returns:
        dict: ``round3a_maxrel``, ``shot_maxrel``, ``closure`` (sample to the
        worst relative binned-vs-exact ``C_F`` over 1'-6'), ``n_compared``,
        and ``pass``: a flag per check (``round3a``, ``shot``, and
        ``closure_<sample>`` for every weighted sample) with the thresholds
        of the predictions file.  Any NaN in the new file fails its check.
    """
    worst, n = 0.0, 0
    weighted = [sname(b, w) for b in BASES for w, _ in WEIGHTINGS[1:]]
    prefixes = ('P2D_', 'Yx_', 'Ymed_', 'eta_', 'w_', 'k0_')
    for key in d.files:
        if (not (key.startswith(prefixes) or key in ('k_mean', 'counts'))
                or any(s in key for s in weighted) or key not in ref.files):
            continue
        a, b = np.asarray(d[key], float), np.asarray(ref[key], float)
        ok = np.isfinite(b) & (b != 0)
        if np.any(ok & ~np.isfinite(a)):
            worst = np.inf
        elif ok.any():
            worst = max(worst, float(np.max(np.abs(a[ok] / b[ok] - 1.0))))
        n += 1
    shot = 0.0
    for s in d['meta_samples']:
        if f'meta_n_eff_{s}' in d.files:
            want = float(d['meta_area_arcmin2']) / float(d[f'meta_n_eff_{s}'])
            dev = abs(float(d[f'shot_{s}']) / want - 1.0)
            shot = max(shot, dev if np.isfinite(dev) else np.inf)
    closure = {}
    radii = d['radii']
    use = (radii >= 1.0 - 1e-9) & (radii <= 6.0 + 1e-9)
    for s in d['meta_samples']:
        ex = cka.split(d, 'DSigma', sample=str(s))['C'][use]
        bn = cka.binned_split(d, 'DSigma', sample=str(s))['C'][use]
        dev = np.abs(bn / ex - 1.0)
        closure[str(s)] = (float(np.max(dev)) if np.all(np.isfinite(dev))
                           else np.inf)
    flags = {'round3a': bool(n > 0 and worst < ROUND3A_RTOL),
             'shot': bool(shot < SHOT_RTOL)}
    # "No worse than the unweighted sample's in the same file, and < 0.5 %".
    for b in BASES:
        for w, _ in WEIGHTINGS[1:]:
            s = sname(b, w)
            flags[f'closure_{s}'] = bool(closure[s] < CLOSURE_TOL
                                         and closure[s] <= closure[b])
    return {'round3a_maxrel': worst, 'n_compared': n, 'shot_maxrel': shot,
            'closure': closure, 'pass': flags}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def log_edges(d):
    """The log-bin edges of ``round3a_ck_analysis.harmonic_C``, 1/arcmin."""
    kmin = np.nanmin(d['k_mean'][d['counts'] > 0])
    kmax = np.nanmax(d['k_mean'])
    return np.logspace(np.log10(kmin * 0.999), np.log10(kmax * 1.001),
                       int(np.ceil(np.log10(kmax / kmin) * PER_DECADE)) + 1)


def spectra_stats(d, s):
    """Harmonic-space coefficients of one galaxy sample.

    Args:
        d (np.lib.npyio.NpzFile): A ``ck_spectra`` file.
        s (str): Sample name.

    Returns:
        dict: ``k`` (h/Mpc) and arrays ``r_raw_<X>`` (X in m, b, e, t),
        ``r_sub_m``, ``E``, ``C``.
    """
    names = ['mm', 'bm', 'bb', 'em', 'ee', 'be',
             f'gm_{s}', f'bg_{s}', f'eg_{s}', f'gg_{s}']
    kc, sp = lib.rebin_spectra(d['counts'], d['k_mean'],
                               {n: d[f'P2D_{n}'] for n in names},
                               log_edges(d))
    P = {('m', 'm'): sp['mm'], ('b', 'm'): sp['bm'], ('b', 'b'): sp['bb'],
         ('e', 'm'): sp['em'], ('e', 'e'): sp['ee'], ('b', 'e'): sp['be'],
         ('g', 'm'): sp[f'gm_{s}'], ('b', 'g'): sp[f'bg_{s}'],
         ('e', 'g'): sp[f'eg_{s}'], ('g', 'g'): sp[f'gg_{s}']}
    add_convention_t(P, float(d['meta_f_b']))
    shot = float(d[f'shot_{s}'])
    pgg = P[('g', 'g')]
    out = {'k': kc / float(d['meta_mpc_per_arcmin'])}
    for X in ('m', 'b', 'e', 't'):
        out[f'r_raw_{X}'] = (P[rp._pair_key('g', X)]
                             / np.sqrt(pgg * P[(X, X)]))
    out['r_sub_m'] = P[('g', 'm')] / np.sqrt((pgg - shot) * P[('m', 'm')])
    out['E'] = (pgg - P[('g', 'm')] ** 2 / P[('m', 'm')]) / shot
    out['C_direct'] = (P[('b', 'm')] * P[('g', 'm')]
                       / (P[('m', 'm')] * P[('b', 'g')]))
    # C(k) through the round-two wiring; the direct ratio checks the wiring.
    kh, cks = cka.harmonic_C(d, samples=(s,), gas='b', conv='C',
                             per_decade=PER_DECADE)
    if not (np.allclose(kh, out['k'], rtol=1e-12)
            and np.allclose(cks[s], out['C_direct'], rtol=1e-10,
                            equal_nan=True)):
        raise RuntimeError(f'C(k) wiring mismatch for sample {s}.')
    out['C'] = cks[s]
    return out


def at_k(stats, key, k_set=K_SET):
    """Interpolate a statistic to the quoted wavenumbers in log k."""
    k = stats['k']
    y = stats[key]
    ok = np.isfinite(y)
    return np.interp(np.log(k_set), np.log(k[ok]), y[ok])


def in_range(stats, key, krange):
    """Values of a statistic inside a k range (h/Mpc)."""
    k = stats['k']
    sel = (k >= krange[0]) & (k <= krange[1])
    return stats[key][sel]


def doubly_filtered(d, s, filt='DSigma'):
    """Doubly filtered coefficients (formalism Eq. 40) of one sample.

    Args:
        d (np.lib.npyio.NpzFile): A ``ck_spectra`` file.
        s (str): Sample name.
        filt (str, optional): Base filter.

    Returns:
        dict: ``r_gm``, ``r_gb``, ``r_ge`` over the aperture grid.
    """
    y = {p: np.asarray(d[f'Y2_{p}_{filt}'], float)
         for p in ('mm', 'bb', 'ee', f'gm_{s}', f'gg_{s}', f'bg_{s}',
                   f'eg_{s}')}
    root = lambda a, b: np.sqrt(np.where(a * b > 0, a * b, np.nan))
    return {'r_gm': y[f'gm_{s}'] / root(y[f'gg_{s}'], y['mm']),
            'r_gb': y[f'bg_{s}'] / root(y[f'gg_{s}'], y['bb']),
            'r_ge': y[f'eg_{s}'] / root(y[f'gg_{s}'], y['ee'])}


def filtered(d, s):
    """Exact filtered DSigma quantities of one sample over the radii.

    Args:
        d (np.lib.npyio.NpzFile): A ``ck_spectra`` file.
        s (str): Sample name.

    Returns:
        dict: ``radii``, ``C``, ``W``, ``M`` (baryons, Convention C) and
        ``rF_gm``, ``rF_gb``, ``rF_ge`` (Eq. 37, self-pairs removed), and
        the doubly filtered ``rt_gm``, ``rt_gb``, ``rt_ge``.
    """
    sp = cka.split(d, 'DSigma', sample=s, gas='b', conv='C')
    Y, _, radii = cka.amplitudes(d, 'DSigma', s)
    out = {'radii': radii, 'C': sp['C'], 'W': sp['W'], 'M': sp['M']}
    for X in ('m', 'b', 'e'):
        out[f'rF_g{X}'] = (Y[rp._pair_key('g', X)]
                           / np.sqrt(Y[('g', 'g')] * Y[(X, X)]))
    for key, v in doubly_filtered(d, s).items():
        out[key.replace('r_', 'rt_')] = v
    return out


def response_range(d):
    """DSigma(1')'s k05-k95 in h/Mpc, against this run's CDM spectrum."""
    good = d['counts'] > 0
    k = d['k_mean'][good]
    q = lib.response_quantiles_values(
        k, d['P2D_mm'][good], kn.w_dsigma(k, 1.0, float(d['meta_dr_arcmin'])))
    return (q[0] / float(d['meta_mpc_per_arcmin']),
            q[2] / float(d['meta_mpc_per_arcmin']))


def analyse(data, refs):
    """Every number of the analysis.

    Args:
        data (dict): ``{zkey: {label: npz}}`` of the weighted-sample files.
        refs (dict): The same for the Round 3A files.

    Returns:
        dict: Results keyed by tuples.
    """
    res = {}
    for zkey, runs in data.items():
        # The fiducial FLAMINGO run's range, as Round 3A.
        res[('range1', zkey)] = response_range(runs['L1_m9_fiducial'])
        for label, d in runs.items():
            res[('accept', zkey, label)] = acceptance(d, refs[zkey][label])
            for base in BASES:
                for w, _ in WEIGHTINGS:
                    s = sname(base, w)
                    key = (zkey, label, base, w)
                    res[('spec',) + key] = spectra_stats(d, s)
                    res[('filt',) + key] = filtered(d, s)
                    n = int(d[f'meta_n_gal_{s}'])
                    n_eff = (float(d[f'meta_n_eff_{s}']) if w else float(n))
                    res[('neff',) + key] = (n, n_eff)
                    res[('mmin',) + key] = (float(d[f'meta_log10_m_min_{s}'])
                                            if w else np.nan)
    return res


# ---------------------------------------------------------------------------
# Scoring, exactly as the predictions file states the thresholds
# ---------------------------------------------------------------------------

def cells(data):
    return [(z, l) for z in data for l, _ in RUNS]


def score(data, res):
    """Score P1-P6 of the predictions file.

    Args:
        data (dict): The loaded files.
        res (dict): Output of :func:`analyse`.

    Returns:
        list: ``(id, verdict, detail)`` tuples.
    """
    out = []
    cl = cells(data)
    ks = np.array(K_SET)

    def ratio(z, l, b, w):
        n, n_eff = res[('neff', z, l, b, w)]
        return n_eff / n

    # P1
    r23 = [ratio(z, l, b, 'ms23') for z, l in cl for b in BASES]
    p1a = all(0.75 <= x <= 0.93 for x in r23)
    dens = []
    for z, l in cl:
        lo_dens = 'alt' if z == 'z05' else 'fid'    # the 1e-3 sample
        hi_dens = 'fid' if z == 'z05' else 'alt'    # the 5e-4 sample
        dens.append(ratio(z, l, lo_dens, 'ms23') < ratio(z, l, hi_dens, 'ms23'))
    p1b = all(dens)
    p1c = all(ratio(z, l, b, 'ms23f10') > ratio(z, l, b, 'ms23')
              for z, l in cl for b in BASES)
    rmh = [ratio(z, l, b, 'mh') for z, l in cl for b in BASES]
    p1d = all(0.15 <= x <= 0.6 for x in rmh)
    out.append(('P1 ms23 N_eff/N in [0.75, 0.93]', p1a,
                f'range {min(r23):.3f}-{max(r23):.3f}'))
    out.append(('P1 ms23 N_eff/N lower for 1e-3 than 5e-4', p1b,
                f'{sum(dens)}/{len(dens)} cells'))
    out.append(('P1 ms23f10 N_eff/N above ms23', p1c,
                f'{len(cl) * len(BASES)} samples'))
    out.append(('P1 mh N_eff/N in [0.15, 0.6]', p1d,
                f'range {min(rmh):.3f}-{max(rmh):.3f}'))

    # P2 (fiducial sample)
    def rr(z, l, w, X='m'):
        return at_k(res[('spec', z, l, 'fid', w)], f'r_raw_{X}')
    up = [np.all(rr(z, l, 'mh') > rr(z, l, '')) and
          np.all((rr(z, l, 'mh') - rr(z, l, ''))[ks >= 2] >= 0.03)
          for z, l in cl]
    out.append(('P2 mh raises r_raw_gm everywhere, >= 0.03 at k >= 2', all(up),
                f'{sum(up)}/{len(cl)} cells'))
    d23 = [rr(z, l, 'ms23') - rr(z, l, '') for z, l in cl]
    small = all(np.all(np.abs(x) <= 0.03) for x in d23)
    lowk = sum(bool(np.all(x[ks <= 2] > 0)) for x in d23)
    out.append(('P2 ms23 |dr_raw_gm| <= 0.03 everywhere', small,
                f'max |d| {max(np.max(np.abs(x)) for x in d23):.4f}'))
    out.append(('P2 ms23 raises r_raw_gm at k <= 2 in >= 6/8', lowk >= 6,
                f'{lowk}/8 cells'))
    btw = [np.all((np.minimum(rr(z, l, ''), rr(z, l, 'ms23')) - 1e-12
                   <= rr(z, l, 'ms23f10'))
                  & (rr(z, l, 'ms23f10')
                     <= np.maximum(rr(z, l, ''), rr(z, l, 'ms23')) + 1e-12))
           for z, l in cl]
    out.append(('P2 ms23f10 between unweighted and ms23', all(btw),
                f'{sum(btw)}/8 cells'))
    for w in ('ms23', 'ms23f10', 'mh'):
        agree = 0
        for z, l in cl:
            sm = np.sign(np.mean(rr(z, l, w) - rr(z, l, '')))
            agree += all(np.sign(np.mean(rr(z, l, w, X) - rr(z, l, '', X)))
                         == sm for X in ('b', 'e'))
        out.append((f'P2 r_raw_gb, r_raw_ge move with r_raw_gm ({w}) in '
                    '>= 6/8', agree >= 6, f'{agree}/8 cells (sign of the '
                    'mean change over the quoted k)'))

    # P3
    hk = ks >= 2
    def E(z, l, w):
        return at_k(res[('spec', z, l, 'fid', w)], 'E')
    lower = [bool(np.all(E(z, l, 'mh')[hk] < E(z, l, '')[hk])) for z, l in cl]
    out.append(('P3 mh lowers E at k = 2-7 in all cells', all(lower),
                f'{sum(lower)}/8 cells'))
    lt20 = [bool(np.all((E(z, l, '') - E(z, l, 'ms23'))[hk]
                        < 0.2 * E(z, l, '')[hk])) for z, l in cl]
    out.append(('P3 ms23 lowers E by < 20 per cent', all(lt20),
                f'{sum(lt20)}/8 cells'))
    rng = {z: res[('range1', z)] for z in data}
    sub_up = sum(
        np.median(in_range(res[('spec', z, l, 'fid', 'mh')], 'r_sub_m',
                           rng[z]))
        > np.median(in_range(res[('spec', z, l, 'fid', '')], 'r_sub_m',
                             rng[z])) for z, l in cl)
    def i1(z, l):
        radii = res[('filt', z, l, 'fid', '')]['radii']
        return int(np.argmin(np.abs(radii - 1.0)))
    rt_up = sum(res[('filt', z, l, 'fid', 'mh')]['rt_gm'][i1(z, l)]
                > res[('filt', z, l, 'fid', '')]['rt_gm'][i1(z, l)]
                for z, l in cl)
    out.append(('P3 mh moves r_sub_gm further above 1 (median over '
                "DSigma(1') range) in >= 6/8", sub_up >= 6, f'{sub_up}/8'))
    out.append(("P3 mh moves r~_gm(DSigma, 1') further above 1 in >= 6/8",
                rt_up >= 6, f'{rt_up}/8'))

    # P4
    def D(z, l, b, w):
        return float(np.median(np.abs(
            in_range(res[('spec', z, l, b, w)], 'C', rng[z]) - 1.0)))
    for b in BASES:
        n_mh = sum(D(z, l, b, 'mh') < 0.9 * D(z, l, b, '') for z, l in cl)
        out.append((f'P4 mh moves C(k) towards 1 ({b}) in >= 7/8', n_mh >= 7,
                    f'{n_mh}/8'))
    n23 = sum(D(z, l, 'fid', 'ms23') < 0.9 * D(z, l, 'fid', '') for z, l in cl)
    out.append(('P4 ms23 moves C(k) towards 1 (fid) in >= 6/8', n23 >= 6,
                f'{n23}/8'))
    less = sum(D(z, l, 'fid', 'ms23') >= D(z, l, 'fid', 'mh') for z, l in cl)
    out.append(('P4 ms23 by less than mh in every cell', less == 8,
                f'{less}/8'))

    # P5
    def f1(z, l, w, q):
        return float(res[('filt', z, l, 'fid', w)][q][i1(z, l)])
    cf = sum(abs(f1(z, l, 'mh', 'C') - 1) < 0.9 * abs(f1(z, l, '', 'C') - 1)
             for z, l in cl)
    out.append(("P5 mh moves C_F(1') towards 1 in all cells", cf == 8,
                f'{cf}/8'))
    mw = sum(abs(np.log(f1(z, l, 'mh', 'M') / f1(z, l, '', 'M')))
             > abs(np.log(f1(z, l, 'mh', 'W') / f1(z, l, '', 'W')))
             for z, l in cl)
    out.append(("P5 change carried by M_F (|dlnM| > |dlnW|) in >= 6/8",
                mw >= 6, f'{mw}/8'))
    dW = max(abs(f1(z, l, w, 'W') - f1(z, l, '', 'W'))
             for z, l in cl for w in ('ms23', 'ms23f10', 'mh'))
    out.append(('P5 |dW_F(1\')| <= 0.02 for every weighting', dW <= 0.02,
                f'max {dW:.4f}'))

    # P6
    fla = ('L1_m9_fiducial', 'L1_m9_Jet_fgas-4sigma', 'L1_m9_fgas-8sigma')
    if 'z05' in data:
        c0 = [f1('z05', l, '', 'C') for l in fla]
        cm = [f1('z05', l, 'mh', 'C') for l in fla]
        spread0, spreadm = np.ptp(c0), np.ptp(cm)
        out.append(('P6 FLAMINGO spread of C_F(1\') shrinks by < half (mh)',
                    spreadm >= 0.5 * spread0,
                    f'{spread0:.4f} -> {spreadm:.4f}'))
        out.append(('P6 ordering fid < Jet < fgas-8sigma kept (mh)',
                    cm[0] < cm[1] < cm[2],
                    ', '.join(f'{c:.4f}' for c in cm)))
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def report(data, res, scores):
    """Print every table."""
    cl = cells(data)
    print('Mass-weighted galaxy samples: analysis '
          f'(written {datetime.now():%Y-%m-%d %H:%M})')
    print('Predictions: docs/cross_corr/predictions/2026-11-21_mstar_weighted.md')
    print('Weightings: ms23 = M*^(2/3); ms23f10 = M*^(2/3) + M_min^(2/3) '
          '(lowest 10 %); mh = parent FoF GroupMass.\n')

    print('== Acceptance (thresholds of the predictions file) ==')
    failed = []
    for z, l in cl:
        a = res[('accept', z, l)]
        bad = [k for k, ok in a['pass'].items() if not ok]
        failed += [f'{cell_label(z, l)}: {k}' for k in bad]
        print(f"  {'PASS' if not bad else 'FAIL'} {cell_label(z, l):22s} vs "
              f"Round 3A: worst rel {a['round3a_maxrel']:.2e} over "
              f"{a['n_compared']} arrays; shot {a['shot_maxrel']:.1e}")
        print('       closure (binned vs exact C_F, 1\'-6\'): '
              + ', '.join(f'{s} {v:.2e}' for s, v in a['closure'].items()))
    if failed:
        print('  ACCEPTANCE FAILED for: ' + '; '.join(failed))
        print('  The predictions file requires these checks to pass before '
              'interpretation; the scores below are printed for the record '
              'only where they depend on the failed samples.')
    for z in data:
        k05, k95 = res[('range1', z)]
        print(f"  DSigma(1') response range at z{SNAPSHOTS[z]['z']}: "
              f'{k05:.2f}-{k95:.2f} h/Mpc')

    print('\n== N_eff/N and log10 M_min ==')
    for z, l in cl:
        for b in BASES:
            parts = []
            for w, _ in WEIGHTINGS[1:]:
                n, n_eff = res[('neff', z, l, b, w)]
                mm = res[('mmin', z, l, b, w)]
                parts.append(f'{w} {n_eff / n:.3f}'
                             + (f' (log M_min {mm:.3f})'
                                if np.isfinite(mm) else ''))
            n = res[('neff', z, l, b, '')][0]
            print(f'  {cell_label(z, l):22s} {b} ({SNAPSHOTS[z][b]}, N={n}): '
                  + '; '.join(parts))

    header = '  '.join(f'{k:>6g}' for k in K_SET)
    for stat, title in (('r_raw_m', 'r_raw_gm(k), shot noise included'),
                        ('r_raw_b', 'r_raw_gb(k)'), ('r_raw_e', 'r_raw_ge(k)'),
                        ('r_raw_t', 'r_raw_gt(k), total matter'),
                        ('E', 'E(k) = sigma^2 / S_w'),
                        ('r_sub_m', 'r_sub_gm(k), Poisson subtracted'),
                        ('C', 'C(k), baryons, Convention C')):
        for b in BASES:
            print(f'\n== {title}; {b} sample; k = {header} h/Mpc ==')
            for z, l in cl:
                for w, _ in WEIGHTINGS:
                    v = at_k(res[('spec', z, l, b, w)], stat)
                    print(f'  {cell_label(z, l):22s} {w or "unw":8s} '
                          + '  '.join(f'{x:6.3f}' for x in v))

    for b in BASES:
        print(f"\n== Over DSigma(1')'s k05-k95, {b}: median r_raw_gm, "
              'median |C(k)-1| ==')
        for z, l in cl:
            parts = []
            for w, _ in WEIGHTINGS:
                st = res[('spec', z, l, b, w)]
                r = np.median(in_range(st, 'r_raw_m', res[('range1', z)]))
                dd = np.median(np.abs(in_range(st, 'C', res[('range1', z)])
                                      - 1))
                parts.append(f'{w or "unw"} {r:.3f}/{dd:.3f}')
            print(f'  {cell_label(z, l):22s} ' + '; '.join(parts))

    rh = '  '.join(f"{r:>5g}'" for r in R_SET)
    for b in BASES:
        for q, title in (('C', 'C_F'), ('W', 'W_F'), ('M', 'M_F'),
                         ('rF_gm', 'r^F_gm (Eq. 37)'), ('rF_gb', 'r^F_gb'),
                         ('rt_gm', 'r~_gm (Eq. 40)')):
            print(f'\n== DSigma {title}; {b} sample; R = {rh} ==')
            for z, l in cl:
                for w, _ in WEIGHTINGS:
                    f = res[('filt', z, l, b, w)]
                    idx = [int(np.argmin(np.abs(f['radii'] - r)))
                           for r in R_SET]
                    print(f'  {cell_label(z, l):22s} {w or "unw":8s} '
                          + '  '.join(f'{f[q][i]:6.3f}' for i in idx))

    print('\n== Predictions, scored ==')
    for name, ok, detail in scores:
        print(f"  {'HELD  ' if ok else 'FAILED'} {name}: {detail}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_spectra(data, res, zkey, base, fig_dir):
    """r_raw_gm, E, C(k) and r_sub_gm against k, runs in columns."""
    rows = (('r_raw_m', r'$r^{\rm raw}_{gm}(k)$'),
            ('E', r'$\sigma^2/S_w$'),
            ('C', r'$C(k)$'),
            ('r_sub_m', r'$r^{\rm sub}_{gm}(k)$'))
    fig, axes = plt.subplots(len(rows), len(RUNS), figsize=(16, 13),
                             sharex=True, sharey='row')
    k05, k95 = res[('range1', zkey)]
    for j, (label, title) in enumerate(RUNS):
        for i, (stat, ylab) in enumerate(rows):
            ax = axes[i, j]
            for w, leg in WEIGHTINGS:
                st = res[('spec', zkey, label, base, w)]
                ax.plot(st['k'], st[stat], color=WCOLOURS[w], lw=1.5,
                        label=leg)
            ax.axvspan(k05, k95, color='0.9', zorder=0)
            ax.axhline(1.0, color='k', lw=0.6, ls=':')
            ax.set_xscale('log')
            if j == 0:
                ax.set_ylabel(ylab)
        axes[0, j].set_title(title)
        axes[-1, j].set_xlabel(r'$k$ [$h$/Mpc]')
    axes[0, 0].set_xlim(0.1, 10)
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[1, 0].set_yscale('log')
    axes[2, 0].set_ylim(0.85, 1.45)
    axes[3, 0].set_yscale('log')
    axes[0, 0].legend(loc='lower left')
    fig.suptitle(f"Mass-weighted galaxies, z ~ {SNAPSHOTS[zkey]['z']}, "
                 f"{SNAPSHOTS[zkey][base]} ({base}); grey: DSigma(1') "
                 'k05-k95')
    fig.tight_layout()
    path = fig_dir / f'mstar_weighted_spectra_{zkey}_{base}.png'
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def fig_filtered(data, res, zkey, base, fig_dir):
    """C_F, M_F, r^F_gm and r^F_gb (DSigma) against R, runs in columns."""
    rows = (('C', r'$C_{F}$'), ('M', r'$M_{F}$'),
            ('rF_gm', r'$r^{F}_{gm}$'),
            ('rF_gb', r'$r^{F}_{gb}$'))
    fig, axes = plt.subplots(len(rows), len(RUNS), figsize=(16, 13),
                             sharex=True, sharey='row')
    for j, (label, title) in enumerate(RUNS):
        for i, (q, ylab) in enumerate(rows):
            ax = axes[i, j]
            for w, leg in WEIGHTINGS:
                f = res[('filt', zkey, label, base, w)]
                ax.plot(f['radii'], f[q], 'o-', ms=3, color=WCOLOURS[w],
                        lw=1.3, label=leg)
            ax.axhline(1.0, color='k', lw=0.6, ls=':')
            ax.axvspan(6.0, 10.5, color='0.93', zorder=0)
            if j == 0:
                ax.set_ylabel(ylab)
        axes[0, j].set_title(title)
        axes[-1, j].set_xlabel(r'$R$ [arcmin]')
    axes[0, 0].legend(loc='upper right')
    fig.suptitle(f"Mass-weighted galaxies, DSigma, z ~ "
                 f"{SNAPSHOTS[zkey]['z']}, {SNAPSHOTS[zkey][base]} ({base}); "
                 "grey: beyond the 1'-6' data range")
    fig.tight_layout()
    path = fig_dir / f'mstar_weighted_filtered_{zkey}_{base}.png'
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------

def main(npz_dir, ref_dir, fig_root, verbose=True):
    """Run the analysis.

    Args:
        npz_dir (str): The weighted-sample ``ck_spectra`` directory.
        ref_dir (str): The Round 3A ``ck_spectra`` directory.
        fig_root (str): Root of the dated figure directories.
        verbose (bool, optional): Print the report.
    """
    npz_dir, ref_dir = Path(npz_dir), Path(ref_dir)
    now = datetime.now()
    fig_dir = Path(fig_root) / now.strftime('%Y-%m') / now.strftime('%m-%d')
    fig_dir.mkdir(parents=True, exist_ok=True)
    data = {z: load(npz_dir, z) for z in SNAPSHOTS}
    refs = {z: {l: np.load(npz_path(ref_dir, z, l), allow_pickle=True)
                for l, _ in RUNS} for z in SNAPSHOTS}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        res = analyse(data, refs)
        scores = score(data, res)
        paths = [fig(data, res, z, b, fig_dir) for z in data for b in BASES
                 for fig in (fig_spectra, fig_filtered)]
        buf = io.StringIO()
        with redirect_stdout(buf):
            report(data, res, scores)
    text = buf.getvalue()
    if verbose:
        print(text)
        for p in paths:
            print(f'Wrote {p}')

    flat = {}
    for key, value in res.items():
        name = '__'.join(str(k) for k in key)
        if key[0] in ('spec', 'filt'):
            for sub, arr in value.items():
                flat[f'{name}__{sub}'] = np.asarray(arr)
        elif key[0] == 'accept':
            flat[f'{name}__round3a_maxrel'] = value['round3a_maxrel']
            flat[f'{name}__shot_maxrel'] = value['shot_maxrel']
            for s, v in value['closure'].items():
                flat[f'{name}__closure__{s}'] = v
        else:
            flat[name] = np.asarray(value)
    lib.save_npz_atomic(npz_dir / 'mstar_weighted_analysis.npz', **flat)
    lib.write_text_atomic(npz_dir / 'mstar_weighted_analysis.txt', text)
    lib.write_text_atomic(fig_dir / 'mstar_weighted_analysis.txt', text)
    print(f"Wrote {npz_dir / 'mstar_weighted_analysis.txt'} and .npz, and a "
          f'copy of the text in {fig_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Analysis of the mass-weighted galaxy samples.')
    parser.add_argument('--npz-dir',
                        default='../data/cross_corr_C/mstar_weighted/')
    parser.add_argument('--ref-dir', default='../data/cross_corr_C/round3a/')
    parser.add_argument('--fig-root', default='../figures/')
    args = parser.parse_args()
    main(args.npz_dir, args.ref_dir, args.fig_root)
