"""dsigma_lensing_analysis.py
============================
The cross-correlation programme's numbers for the v2 filter
(``DSigma_lensing``), scored against
``docs/cross_corr/predictions/2026-12-08_dsigma_lensing.md``.

Reads, and recomputes nothing from maps:

- ``data/cross_corr_C/dsigma_lensing/calibration_*.npz``: the map-level
  amplitudes with jackknife realizations at the four redshift slices
  (``make_calibration_factor.py`` with ``lensing_filter``);
- ``data/cross_corr_C/dsigma_lensing/ck_spectra_*.npz``: the spectra, the
  exact amplitudes, the mediated amplitudes and the weighted samples at
  z ~ 0.5 and z ~ 0.26/0.30 (``make_ck_spectra.py`` with ``lensing_filter``);
- for the v1-against-v2 comparison only, the committed v1 products:
  ``data/cross_corr_C/calibration_*.npz``, ``round3a/ck_spectra_*.npz`` and
  ``mstar_weighted/ck_spectra_*.npz``, read at the nine shared apertures.

Every statistic is the one of the record it replaces, with the v2 kernel in
place of the v1 one: the cross-run scatter of ``plot_r_profiles`` and
``tasks_7_to_10_record.md``, the split and ``C(k)`` of
``round3a_ck_analysis``, the electron-to-baryon ratios of
``round3a_diagnostics.e_to_b``, the recovery and window residual of
``plot_task9.report_metrics``, the weighted statistics of
``mstar_weighted_analysis`` and the gains of ``scratch/mstar_weighted_gains.py``.

Outputs ``dsigma_lensing_analysis.txt`` and ``.npz`` next to the products
(the text also in ``figures/YYYY-MM/MM-DD/dsigma_lensing/``).  The npz holds
v2 quantities only; the v1 comparison is in the text.

Usage
-----
    cd scripts/
    python cross_corr/dsigma_lensing_analysis.py
"""

import argparse
import io
import sys
import warnings
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.append('../src/')
sys.path.append(str(Path(__file__).resolve().parent))

import kernels as kn
import rprofiles as rp
import round3a_lib as lib
import round3a_ck_analysis as cka
import mstar_weighted_analysis as mwa
from make_calibration_factor import (add_convention_t, calibration_factors,
                                     suppression)

V2, V1 = rp.LENSING_FILTER, 'DSigma'
RUNS = cka.RUNS                      # (file label, short label)
FLAMINGO = ('L1_m9_fiducial', 'L1_m9_Jet_fgas-4sigma', 'L1_m9_fgas-8sigma')
#: slice -> (TNG300-1 snapshot, FLAMINGO snapshot, title)
SLICES = {'z026': (80, 71, 'z ~ 0.26/0.30'), 'z05': (67, 67, 'z ~ 0.5'),
          'z075': (57, 62, 'z ~ 0.75'), 'z10': (50, 57, 'z ~ 1.0')}
CK_SLICES = ('z05', 'z026')
BASES = ('fid', 'alt')
WEIGHTINGS = ('ms23', 'ms23f10', 'mh')
SHORT = dict(RUNS)


def snapshot(slice_, label):
    return SLICES[slice_][0 if label.startswith('TNG') else 1]


def at(values, src_radii, radii):
    """Values of an array over ``src_radii`` at the apertures ``radii``."""
    idx = [int(np.flatnonzero(np.abs(src_radii - R) <= 1e-9)[0]) for R in radii]
    return np.asarray(values)[..., idx]


def scatter(stack):
    """Cross-run scatter: std (ddof 1) over the mean, per aperture."""
    stack = np.asarray(stack, dtype=float)
    return np.std(stack, axis=0, ddof=1) / np.abs(np.mean(stack, axis=0))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_calibration(v2_dir, v1_dir):
    """Calibration files of every slice, v2 and the committed v1.

    Returns:
        dict: ``{slice: {label: (v2 npz, v1 npz)}}``.

    Raises:
        SystemExit: If a v2 file is missing or failed its regression check.
    """
    out = {}
    for slice_ in SLICES:
        out[slice_] = {}
        for label, _ in RUNS:
            name = f'calibration_{label}_{snapshot(slice_, label)}_yz.npz'
            path = Path(v2_dir) / name
            if not path.exists():
                raise SystemExit(f'Missing {path}.')
            d = np.load(path, allow_pickle=True)
            if 'meta_reg_pass' not in d.files or not bool(d['meta_reg_pass']):
                raise SystemExit(f'{path} failed its regression check; '
                                 'refusing to interpret it.')
            out[slice_][label] = (d, np.load(Path(v1_dir) / name,
                                             allow_pickle=True))
    return out


def load_ck(npz_dir):
    """``ck_spectra`` files of the two slices that have them."""
    out = {}
    for z in CK_SLICES:
        out[z] = {}
        for label, _ in RUNS:
            path = Path(npz_dir) / f'ck_spectra_{label}_{snapshot(z, label)}_yz.npz'
            if not path.exists():
                raise SystemExit(f'Missing {path}.')
            d = np.load(path, allow_pickle=True)
            lib.require_regression_pass(d, path)
            out[z][label] = d
    return out


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def response_quantiles(d, kind, radii, edges=None):
    """``k_05, k_50, k_95`` of every aperture against the run's ``P_mm``.

    Args:
        d (np.lib.npyio.NpzFile): A ``ck_spectra`` file.
        kind (str): ``V2`` (needs ``edges``) or ``V1``.
        radii (np.ndarray): Apertures, arcmin.
        edges (np.ndarray, optional): Lensing bin edges, arcmin.

    Returns:
        np.ndarray: Shape ``(n_radii, 3)``, h/Mpc.
    """
    good = (d['counts'] > 0) & np.isfinite(d['P2D_mm'])
    k, p = d['k_mean'][good], d['P2D_mm'][good]
    out = []
    for i, R in enumerate(radii):
        w = (kn.w_dsigma_lensing(k, edges[i], edges[i + 1]) if kind == V2
             else kn.w_dsigma(k, R, float(d['meta_dr_arcmin'])))
        out.append(lib.response_quantiles_values(k, p, w))
    return np.asarray(out) / float(d['meta_mpc_per_arcmin'])


def recovery_and_smear(d, filt, radii, k50):
    """Uncorrected Route B recovery and the window residual, one run.

    ``plot_task9.report_metrics``: the recovery is the mean over the
    apertures of ``(Y_gb/Y_gm) / (Y_bm/Y_mm) = 1/C`` (Convention C); the
    residual is the mean of ``(f_m + f_b x_F)^2`` over the mean of the
    measured ``P_tt/P_mm`` at each aperture's ``k_50``, minus 1.
    """
    Y, _, axis = cka.amplitudes(d, filt, 'fid')
    fac = calibration_factors(Y, gas='b')
    f_b = float(d['meta_f_b'])
    C = at(fac['C'], axis, radii)
    x = at(fac['x'], axis, radii)
    good = (d['counts'] > 0) & np.isfinite(d['P2D_mm'])
    P = {('m', 'm'): d['P2D_mm'][good], ('b', 'm'): d['P2D_bm'][good],
         ('b', 'b'): d['P2D_bb'][good]}
    add_convention_t(P, f_b)
    k_h = d['k_mean'][good] / float(d['meta_mpc_per_arcmin'])
    direct = np.interp(k50, k_h, P[('t', 't')] / P[('m', 'm')])
    return (float(np.mean(1.0 / C)),
            float(np.mean(suppression(x, f_b, 'C')) / np.mean(direct) - 1.0))


def e_to_b(cal, filt, radii):
    """Electron-to-baryon ratios of one calibration file at ``radii``."""
    src = cal['radii']
    out = {}
    for tag, (num, den) in (('matter', ('bm', 'em')), ('galaxy', ('bg', 'eg')),
                            ('total', ('bt', 'et'))):
        out[tag] = at(cal[f'Y_{num}_{filt}'] / cal[f'Y_{den}_{filt}'], src, radii)
        jk = cal[f'Yjk_{num}_{filt}'] / cal[f'Yjk_{den}_{filt}']
        out[f'{tag}_err'] = at(rp.jackknife_error(jk, axis=0), src, radii)
    return out


def weighted_quantities(d, filt, base, w, radii):
    """Split, gains and the f_gas-like shift of one weighted sample."""
    s0, sw = base, mwa.sname(base, w)
    out = {}
    for tag, s in (('0', s0), ('w', sw)):
        sp = cka.split(d, filt, sample=s, gas='b', conv='C')
        for q in 'CWM':
            out[f'{q}{tag}'] = at(sp[q], sp['axis'], radii)
    Y0, _, axis = cka.amplitudes(d, filt, s0)
    Yw, _, _ = cka.amplitudes(d, filt, sw)
    ke, kt = rp._pair_key('g', 'e'), rp._pair_key('g', 't')
    out['gain_e'] = at(Yw[ke] / Y0[ke], axis, radii)
    out['gain_t'] = at(Yw[kt] / Y0[kt], axis, radii)
    out['shift'] = out['gain_e'] / out['gain_t']
    return out


def rng(values, fmt='.3f'):
    values = np.asarray(values, dtype=float)
    return f'{np.nanmin(values):{fmt}}-{np.nanmax(values):{fmt}}'


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------

def analyse(cal, ck, v1_r3, v1_mw):
    """Every number; returns ``(res, scores)``.

    Args:
        cal (dict): Output of :func:`load_calibration`.
        ck (dict): The v2 ``ck_spectra`` files, ``{z: {label: npz}}``.
        v1_r3 (dict): The Round 3A (v1) ``ck_spectra`` files.
        v1_mw (dict): The mass-weighted (v1) ``ck_spectra`` files.
    """
    res, scores = {}, []
    labels = [l for l, _ in RUNS]

    # ---- acceptance check 4, and the calibration factors -----------------
    # One aperture grid for every product (checked), so the 1' and 6' indices
    # are common to the calibration, spectra and weighted sections.
    grid = cal['z05'][labels[0]][0]['radii']
    for d in ([c[0] for v in cal.values() for c in v.values()]
              + [d for v in ck.values() for d in v.values()]):
        if not np.array_equal(d['radii'], grid):
            raise SystemExit('The v2 products do not share one aperture grid.')
    i1, i6 = int(np.argmin(abs(grid - 1.0))), int(np.argmin(abs(grid - 6.0)))
    finite_max = lambda a: float(np.max(a)) if np.all(np.isfinite(a)) else np.inf

    print('== Acceptance ==')
    worst_id, worst_map = 0.0, 0.0
    for z in CK_SLICES:
        for label in labels:
            d, c = ck[z][label], cal[z][label][0]
            for gas in ('b', 'e'):
                for conv, key in (('C', f'C_{gas}_{V2}'), ('T', f'C_t_{gas}_{V2}')):
                    sp = cka.split(d, V2, sample='fid', gas=gas, conv=conv)
                    worst_id = max(worst_id, finite_max(np.abs(sp['W'] * sp['M'] / sp['C'] - 1.0)))
                    worst_map = max(worst_map, finite_max(np.abs(c[key] / sp['C'] - 1.0)))
                    res[('split', z, label, gas, conv)] = sp
    print(f'  regression against the committed v1 products: pass for all {sum(len(v) for v in cal.values())} '
          f'calibration and {sum(len(v) for v in ck.values())} spectra files (the loaders refuse a failure); worst '
          f'relative difference {max(float(c[0]["meta_reg_maxrel"]) for v in cal.values() for c in v.values()):.1e} '
          f'(calibration), {max(float(d["reg_maxrel_all"]) for v in ck.values() for d in v.values()):.1e} (spectra)')
    print(f'  check 4: |W M / C - 1| <= {worst_id:.1e}; map-level C against the exact Parseval C <= {worst_map:.1e} '
          '(fiducial sample, b and e, both conventions, z ~ 0.5 and z ~ 0.26/0.30)')
    scores.append(('Acceptance 4: C = W M and map-level C = exact C to 1e-9',
                   worst_id < 1e-9 and worst_map < 1e-9, f'{worst_id:.1e}, {worst_map:.1e}'))

    print('\n== Calibration factor C (v2 filter), with the v1 value at the same aperture ==')
    for slice_, (_, _, title) in SLICES.items():
        print(f'  {title}:')
        for label in labels:
            c2, c1 = cal[slice_][label]
            radii = c2['radii']
            entry = {'radii': radii, 'edges': c2['meta_lensing_edges'], 'z': float(c2['meta_redshift']),
                     'n_gal': int(c2['meta_n_galaxies'])}
            for key in ('C_t_b', 'C_terr_b', 'C_t_e', 'C_terr_e', 'C_b', 'Cerr_b', 'C_e', 'x_t_b', 'x_terr_b',
                        'x_b', 'S_t_b'):
                entry[key] = c2[f'{key}_{V2}']
                if not key.endswith('err_b') and not key.endswith('err_e') and not key.startswith(('x', 'S')):
                    entry[f'v1_{key}'] = at(c1[f'{key}_{V1}'], c1['radii'], radii)
            res[('cal', slice_, label)] = entry
            print(f"    {SHORT[label]:12s} z={entry['z']:.4f} N={entry['n_gal']:6d}  C_T,b(1')={entry['C_t_b'][i1]:.3f}"
                  f"±{entry['C_terr_b'][i1]:.3f} (v1 {entry['v1_C_t_b'][i1]:.3f})  C_T,b(6')={entry['C_t_b'][i6]:.3f}"
                  f"±{entry['C_terr_b'][i6]:.3f} (v1 {entry['v1_C_t_b'][i6]:.3f})  C_T,e(1')={entry['C_t_e'][i1]:.3f} "
                  f"(v1 {entry['v1_C_t_e'][i1]:.3f})  C_C,b(1')={entry['C_b'][i1]:.3f}")
        ct = np.array([res[('cal', slice_, l)]['C_t_b'] for l in labels])
        cc = np.array([res[('cal', slice_, l)]['C_b'] for l in labels])
        print(f"    across the runs: C_T,b(1') {rng(ct[:, i1])}, C_T,b(6') {rng(ct[:, i6])}; max |C_T - C_C| over "
              f"1'-6' {np.max(np.abs(ct - cc)):.4f}; jackknife error of C_T,b at 1' <= "
              f"{max(res[('cal', slice_, l)]['C_terr_b'][i1] for l in labels):.4f}")

    z05 = {l: res[('cal', 'z05', l)] for l in labels}
    d1 = [z05[l]['C_t_b'][i1] - z05[l]['v1_C_t_b'][i1] for l in labels]
    d6 = [z05[l]['C_t_b'][i6] - z05[l]['v1_C_t_b'][i6] for l in labels]
    scores.append(("P1 C_T,b(1') v2 - v1 in [0, 0.04] in 4/4 (z ~ 0.5)", all(0.0 <= d <= 0.04 for d in d1),
                   ', '.join(f'{d:+.3f}' for d in d1)))
    scores.append(("P1 |C_T,b(6') v2 - v1| <= 0.01 in 4/4", all(abs(d) <= 0.01 for d in d6),
                   ', '.join(f'{d:+.3f}' for d in d6)))
    order = [z05[l]['C_t_b'][i1] for l in FLAMINGO]
    scores.append(("P2 ordering fid < Jet < fgas-8sigma in C_T,b(1'), z ~ 0.5", order[0] < order[1] < order[2],
                   ', '.join(f'{c:.3f}' for c in order)))
    z026 = {l: res[('cal', 'z026', l)] for l in labels}
    gap = z026['TNG300-1']['C_t_b'][i1] / z026['L1_m9_fiducial']['C_t_b'][i1] - 1.0
    scores.append(("P8 TNG300-1 above FLAMINGO fiducial by 5-15 per cent in C_T,b(1'), z ~ 0.26/0.30",
                   0.05 <= gap <= 0.15, f'{100 * gap:+.1f} per cent'))

    # ---- scatter ----------------------------------------------------------
    print("\n== Cross-run scatter of C over the nine apertures (std, ddof 1, over the mean; maximum over 1'-6') ==")
    print("   2-code: the same over TNG300-1 and FLAMINGO fiducial; code diff: their |difference| over their mean, "
          "maximum over 1'-6' (sqrt 2 times the 2-code scatter; the records' 'cross-code agreement')")
    print(f"  {'slice':14s} {'gas':3s} {'conv':4s} {'v2 4-run':>9s} {'v1 4-run':>9s} {'v2 2-code':>10s} "
          f"{'v1 2-code':>10s} {'v2 code diff':>13s} {'v1 code diff':>13s} {'v2 mean|C-1|':>13s} {'v1 mean|C-1|':>13s}")
    for slice_, (_, _, title) in SLICES.items():
        for gas in ('b', 'e'):
            for conv, key in (('C', f'C_{gas}'), ('T', f'C_t_{gas}')):
                row = {}
                for tag, pre in (('v2', ''), ('v1', 'v1_')):
                    stack = np.array([res[('cal', slice_, l)][pre + key] for l in labels])
                    row[tag] = (float(scatter(stack).max()), float(scatter(stack[:2]).max()),
                                float(np.mean(np.abs(stack - 1.0))),
                                float(np.max(np.abs(stack[0] - stack[1]) / np.mean(stack[:2], axis=0))))
                res[('scatter', slice_, gas, conv)] = row
                print(f"  {title:14s} {gas:3s} {conv:4s} {row['v2'][0]:9.4f} {row['v1'][0]:9.4f} {row['v2'][1]:10.4f} "
                      f"{row['v1'][1]:10.4f} {row['v2'][3]:13.4f} {row['v1'][3]:13.4f} {row['v2'][2]:13.4f} "
                      f"{row['v1'][2]:13.4f}")
    s = res[('scatter', 'z05', 'b', 'C')]
    scores.append(('P3 cross-run scatter of C (Convention C, z ~ 0.5) below 10 per cent', s['v2'][0] < 0.10,
                   f"{100 * s['v2'][0]:.1f} per cent"))
    scores.append(('P3 that scatter is 0.8-1.5 times the v1 value on the same bins',
                   0.8 <= s['v2'][0] / s['v1'][0] <= 1.5, f"{s['v2'][0] / s['v1'][0]:.2f} (v1 {100 * s['v1'][0]:.1f})"))
    scores.append(('P3 cross-code scatter at z ~ 0.5 below 3 per cent', s['v2'][1] < 0.03,
                   f"{100 * s['v2'][1]:.1f} per cent (v1 {100 * s['v1'][1]:.1f})"))

    # ---- response ranges, C(k), split --------------------------------------
    print('\n== Response range of each aperture, v2 filter (k05 / k50 / k95 in h/Mpc, FLAMINGO fiducial P_mm) ==')
    for z in CK_SLICES:
        d = ck[z]['L1_m9_fiducial']
        radii, edges = d['radii'], d['lensing_edges']
        kq = response_quantiles(d, V2, radii, edges)
        kq1 = response_quantiles(v1_r3[z]['L1_m9_fiducial'], V1, radii)
        res[('kq', z)] = kq
        res[('range1', z)] = (kq[0, 0], kq[0, 2])
        print(f'  {SLICES[z][2]}:')
        for i, R in enumerate(radii):
            print(f"    R={R:5.3f}' bin [{edges[i]:.4f}, {edges[i + 1]:.4f}]: {kq[i, 0]:5.2f} / {kq[i, 1]:5.2f} / "
                  f"{kq[i, 2]:5.2f}   (v1: {kq1[i, 0]:5.2f} / {kq1[i, 1]:5.2f} / {kq1[i, 2]:5.2f})")
        for label in labels:
            res[('k50', z, label)] = response_quantiles(ck[z][label], V2, radii, edges)[:, 1]

    print("\n== C(k), fiducial sample, baryons, Convention C, over the 1' response range of the v2 filter ==")
    for z in CK_SLICES:
        lo, hi = res[('range1', z)]
        allc = []
        for label in labels:
            k, c = cka.harmonic_C(ck[z][label], samples=('fid',), gas='b', conv='C')
            res[('Ck', z, label)] = (k, c['fid'])
            sel = (k >= lo) & (k <= hi)
            allc.append(c['fid'][sel])
            print(f'  {SLICES[z][2]:14s} {SHORT[label]:12s} [{lo:.2f}, {hi:.2f}] h/Mpc: {rng(c["fid"][sel])} '
                  f'(median {np.median(c["fid"][sel]):.3f})')
        print(f'  {SLICES[z][2]:14s} all runs: {rng(np.concatenate(allc))}')

    print("\n== The split C_F = W_F M_F at 1' and 6' (baryons; v1 in brackets, Round 3A files) ==")
    for z in CK_SLICES:
        for conv in ('T', 'C'):
            print(f'  {SLICES[z][2]}, Convention {conv}:')
            for label in labels:
                sp = res[('split', z, label, 'b', conv)]
                radii = sp['axis']
                s1 = cka.split(v1_r3[z][label], V1, sample='fid', gas='b', conv=conv)
                v1 = {q: at(s1[q], s1['axis'], radii) for q in 'CWM'}
                res[('split_v1', z, label, conv)] = v1
                print(f"    {SHORT[label]:12s} 1': C={sp['C'][i1]:.3f} W={sp['W'][i1]:.3f} M={sp['M'][i1]:.3f} "
                      f"[{v1['C'][i1]:.3f} {v1['W'][i1]:.3f} {v1['M'][i1]:.3f}]   6': C={sp['C'][i6]:.3f} "
                      f"W={sp['W'][i6]:.3f} M={sp['M'][i6]:.3f} [{v1['C'][i6]:.3f} {v1['W'][i6]:.3f} "
                      f"{v1['M'][i6]:.3f}]")
            w1 = [res[('split', z, l, 'b', conv)]['W'][i1] for l in labels]
            m1 = [res[('split', z, l, 'b', conv)]['M'][i1] for l in labels]
            print(f"    across the runs at 1': W {rng(w1)} (FLAMINGO spread {np.ptp(w1[1:]):.4f}), M {rng(m1)}")
    w = {l: res[('split', 'z05', l, 'b', 'T')]['W'][i1] for l in labels}
    m = {l: res[('split', 'z05', l, 'b', 'T')]['M'][i1] for l in labels}
    scores.append(("P4 spread of W(1') across the FLAMINGO variants below 0.01 (Convention T, z ~ 0.5)",
                   np.ptp([w[l] for l in FLAMINGO]) < 0.01, f'{np.ptp([w[l] for l in FLAMINGO]):.4f}'))
    scores.append(("P4 M(1') ordered fid < Jet < fgas-8sigma", m[FLAMINGO[0]] < m[FLAMINGO[1]] < m[FLAMINGO[2]],
                   ', '.join(f'{m[l]:.3f}' for l in FLAMINGO)))
    dw = [w[l] - res[('split_v1', 'z05', l, 'T')]['W'][i1] for l in labels]
    scores.append(("P4 W(1') within 0.03 of the v1 value in every run", all(abs(x) <= 0.03 for x in dw),
                   ', '.join(f'{x:+.3f}' for x in dw)))

    print('\n== Uncorrected Route B recovery (mean of 1/C, Convention C) and the window residual, nine apertures ==')
    for z in CK_SLICES:
        rec2, sm2, rec1, sm1 = [], [], [], []
        for label in labels:
            d = ck[z][label]
            radii = d['radii']
            r, s_ = recovery_and_smear(d, V2, radii, res[('k50', z, label)])
            k50_v1 = response_quantiles(v1_r3[z][label], V1, radii)[:, 1]
            r1, s1_ = recovery_and_smear(v1_r3[z][label], V1, radii, k50_v1)
            rec2.append(r), sm2.append(s_), rec1.append(r1), sm1.append(s1_)
            res[('recovery', z, label)] = (r, s_)
        print(f'  {SLICES[z][2]:14s} recovery {rng(rec2)} (v1 on the same bins {rng(rec1)}); window residual '
              f'{rng(100 * np.array(sm2), "+.1f")} per cent (v1 {rng(100 * np.array(sm1), "+.1f")})')
        res[('recovery_range', z)] = (min(rec2), max(rec2), min(sm2), max(sm2))

    # ---- electrons to baryons ---------------------------------------------
    print("\n== Electron-to-baryon step (v1 in brackets): matter-crossed Y_bm/Y_em, total-crossed Y_bt/Y_et, "
          "galaxy-crossed Y_gb/Y_ge ==")
    for slice_, (_, _, title) in SLICES.items():
        print(f'  {title}:')
        for label in labels:
            c2, c1 = cal[slice_][label]
            radii = c2['radii']
            eb, eb1 = e_to_b(c2, V2, radii), e_to_b(c1, V1, radii)
            eb['radii'] = radii
            res[('eb', slice_, label)] = eb
            res[('eb_v1', slice_, label)] = eb1
            print(f"    {SHORT[label]:12s} matter 1' {eb['matter'][i1]:.3f}±{eb['matter_err'][i1]:.3f} "
                  f"[{eb1['matter'][i1]:.3f}]  6' {eb['matter'][i6]:.3f} [{eb1['matter'][i6]:.3f}];  total 1' "
                  f"{eb['total'][i1]:.3f}  6' {eb['total'][i6]:.3f};  galaxy 1' {eb['galaxy'][i1]:.3f} "
                  f"[{eb1['galaxy'][i1]:.3f}]  6' {eb['galaxy'][i6]:.3f}")
        for tag in ('matter', 'total', 'galaxy'):
            v = np.array([res[('eb', slice_, l)][tag] for l in labels])
            print(f"    across the runs, {tag:6s}: 1' {rng(v[:, i1], '.2f')}, 6' {rng(v[:, i6], '.2f')}")
    r1 = [res[('eb', 'z05', l)]['matter'][i1] / res[('eb_v1', 'z05', l)]['matter'][i1] for l in labels]
    r6 = [res[('eb', 'z05', l)]['matter'][i6] / res[('eb_v1', 'z05', l)]['matter'][i6] for l in labels]
    scores.append(("P5 Y_bm/Y_em(1') v2 >= v1 in 4/4 (z ~ 0.5)", all(x >= 1.0 for x in r1),
                   ', '.join(f'{x:.3f}' for x in r1)))
    scores.append(("P5 and by no more than 20 per cent", all(x <= 1.20 for x in r1), f'max {max(r1):.3f}'))
    scores.append(("P5 Y_bm/Y_em(6') within 3 per cent of v1", all(abs(x - 1.0) <= 0.03 for x in r6),
                   ', '.join(f'{x:.3f}' for x in r6)))

    # ---- weighted samples --------------------------------------------------
    print("\n== Weighted samples (Convention C; fid and alt bases; v1 in brackets, mass-weighted files) ==")
    for z in CK_SLICES:
        lo, hi = res[('range1', z)]
        radii = ck[z][labels[0]]['radii']
        use = (radii >= 1.0 - 1e-9) & (radii <= 6.0 + 1e-9)
        for base in BASES:
            for wgt in WEIGHTINGS:
                rows2, rows1, r0, rw = [], [], [], []
                for label in labels:
                    d = ck[z][label]
                    q = weighted_quantities(d, V2, base, wgt, radii)
                    q1 = weighted_quantities(v1_mw[z][label], V1, base, wgt, radii)
                    st0 = mwa.spectra_stats(d, base)
                    stw = mwa.spectra_stats(d, mwa.sname(base, wgt))
                    q['r_raw0'] = float(np.median(mwa.in_range(st0, 'r_raw_m', (lo, hi))))
                    q['r_raww'] = float(np.median(mwa.in_range(stw, 'r_raw_m', (lo, hi))))
                    q['radii'] = radii
                    res[('w', z, base, wgt, label)] = q
                    res[('w_v1', z, base, wgt, label)] = q1
                    rows2.append(q), rows1.append(q1), r0.append(q['r_raw0']), rw.append(q['r_raww'])
                col = lambda rows, key, i: [r[key][i] for r in rows]
                print(f"  {SLICES[z][2]:14s} {base} {wgt:8s} median r_raw_gm over [{lo:.2f}, {hi:.2f}]: {rng(r0)} -> "
                      f"{rng(rw)};  C_F(1') {rng(col(rows2, 'C0', i1))} -> {rng(col(rows2, 'Cw', i1))} "
                      f"[{rng(col(rows1, 'C0', i1))} -> {rng(col(rows1, 'Cw', i1))}];  max |dW(1')| "
                      f"{max(abs(r['Ww'][i1] - r['W0'][i1]) for r in rows2):.4f};  FLAMINGO spread of C_F(1') "
                      f"{np.ptp(col(rows2[1:], 'C0', i1)):.3f} -> {np.ptp(col(rows2[1:], 'Cw', i1)):.3f}")
                print(f"  {'':14s} {'':3s} {'':8s} kSZ-like gain 1' {rng(col(rows2, 'gain_e', i1))} "
                      f"[{rng(col(rows1, 'gain_e', i1))}] 6' {rng(col(rows2, 'gain_e', i6))} mean 1'-6' "
                      f"{rng([r['gain_e'][use].mean() for r in rows2])};  lensing-like gain 1' "
                      f"{rng(col(rows2, 'gain_t', i1))} [{rng(col(rows1, 'gain_t', i1))}] 6' "
                      f"{rng(col(rows2, 'gain_t', i6))};  f_gas shift 1' {rng(col(rows2, 'shift', i1))} "
                      f"[{rng(col(rows1, 'shift', i1))}] 6' {rng(col(rows2, 'shift', i6))} "
                      f"[{rng(col(rows1, 'shift', i6))}] mean 1'-6' {rng([r['shift'][use].mean() for r in rows2])}")
    cells = [(z, l) for z in CK_SLICES for l in labels]
    fall = sum(res[('w', z, 'fid', 'ms23', l)]['Cw'][i1] < res[('w', z, 'fid', 'ms23', l)]['C0'][i1]
               for z, l in cells)
    dW = max(abs(res[('w', z, 'fid', 'ms23', l)]['Ww'][i1] - res[('w', z, 'fid', 'ms23', l)]['W0'][i1])
             for z, l in cells)
    scores.append(("P6 C_F(1') falls under M*^(2/3) in >= 7/8 cells (fiducial samples)", fall >= 7, f'{fall}/8'))
    scores.append(("P6 |dW(1')| < 0.01 in every cell", dW < 0.01, f'max {dW:.4f}'))
    sh2 = [res[('w', 'z05', 'fid', 'ms23', l)]['shift'][i1] for l in labels]
    sh1 = [res[('w_v1', 'z05', 'fid', 'ms23', l)]['shift'][i1] for l in labels]
    scores.append(("P7 simulated f_gas shift (M*^(2/3), 1', z ~ 0.5, fid) above 1 in 4/4", all(x > 1.0 for x in sh2),
                   rng(sh2)))
    scores.append(('P7 its range within 0.03 of the v1 range at both ends',
                   abs(min(sh2) - min(sh1)) <= 0.03 and abs(max(sh2) - max(sh1)) <= 0.03,
                   f'{rng(sh2)} against v1 {rng(sh1)} (record: 1.051-1.089)'))

    print('\n== Predictions and acceptance, scored against predictions/2026-12-08_dsigma_lensing.md ==')
    for name, ok, detail in scores:
        print(f'  [{"PASS" if ok else "FAIL"}] {name}: {detail}')
    return res, scores


def flatten(res):
    """The v2 quantities as a flat npz payload (no v1 arrays)."""
    flat = {}
    for key, value in res.items():
        if key[0].endswith('_v1') or key[0] in ('scatter', 'recovery_range'):
            continue
        name = '__'.join(str(k) for k in key)
        if key[0] == 'Ck':
            flat[f'{name}__k'], flat[f'{name}__fid'] = value
        elif isinstance(value, dict):
            for sub, arr in value.items():
                if not str(sub).startswith('v1_'):
                    flat[f'{name}__{sub}'] = np.asarray(arr)
        else:
            flat[name] = np.asarray(value)
    for key, row in ((k, v) for k, v in res.items() if k[0] == 'scatter'):
        flat['__'.join(str(k) for k in key)] = np.asarray(row['v2'])
    return flat


def main(v2_dir, v1_dir, fig_root):
    """Run the analysis and write the text and the npz."""
    v2_dir, v1_dir = Path(v2_dir), Path(v1_dir)
    now = datetime.now()
    fig_dir = Path(fig_root) / now.strftime('%Y-%m') / now.strftime('%m-%d') / 'dsigma_lensing'
    fig_dir.mkdir(parents=True, exist_ok=True)
    cal = load_calibration(v2_dir, v1_dir)
    ck = load_ck(v2_dir)
    v1_r3 = {z: cka.load(v1_dir / 'round3a', z) for z in CK_SLICES}
    v1_mw = {z: mwa.load(v1_dir / 'mstar_weighted', z) for z in CK_SLICES}
    buf = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        with redirect_stdout(buf):
            print(f'dsigma_lensing_analysis.py, {now:%Y-%m-%d %H:%M}; v2 filter ({V2}) products in {v2_dir}, '
                  f'v1 ({V1}) comparison from {v1_dir}')
            res, scores = analyse(cal, ck, v1_r3, v1_mw)
    text = buf.getvalue()
    print(text)
    lib.write_text_atomic(v2_dir / 'dsigma_lensing_analysis.txt', text)
    lib.write_text_atomic(fig_dir / 'dsigma_lensing_analysis.txt', text)
    lib.save_npz_atomic(v2_dir / 'dsigma_lensing_analysis.npz', **flatten(res))
    print(f"Wrote {v2_dir / 'dsigma_lensing_analysis.txt'} and .npz")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='The v2 filter (DSigma_lensing) in the cross_corr programme: '
                                                 'numbers and scored predictions.')
    parser.add_argument('--v2-dir', default='../data/cross_corr_C/dsigma_lensing/')
    parser.add_argument('--v1-dir', default='../data/cross_corr_C/')
    parser.add_argument('--fig-root', default='../figures/')
    args = parser.parse_args()
    main(args.v2_dir, args.v1_dir, args.fig_root)
