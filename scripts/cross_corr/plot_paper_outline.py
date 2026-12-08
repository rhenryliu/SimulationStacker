"""plot_paper_outline.py
======================
Figures F1-F7 of the paper outline, ``docs/cross_corr/paper_outline/outline.md``.

Plotting only: every number is read from products that are already on disk,
nothing is recomputed from maps or particles, and nothing runs that needs a
compute node.  The filtered quantities are those of the v2 filter
(``DSigma_lensing``), from ``data/cross_corr_C/dsigma_lensing/``.

- F1 ``fig1_calibration_C.png``: the calibration factor C(R) at the four
  redshift slices, Convention T (Route B), baryons (solid, jackknife band)
  and electrons (dashed); from ``calibration_*.npz``.
- F2 ``fig2_Ck_split.png``: C(k) of the fiducial SHAM sample and the split
  C_F = W_F M_F at z ~ 0.5 and z ~ 0.26/0.30; from
  ``dsigma_lensing_analysis.npz``.
- F3 ``fig3_backreaction.png``: the back-reaction B(k) = P_mm^hydro/P_DMO and
  the true suppression against (f_m + f_b x)^2 at z ~ 0.5 (3D spectra, no
  filter); from ``data/cross_corr_C/round3a/stage4_backreaction.npz``.
- F4 ``fig4_electrons_baryons.png``: the electron-to-baryon step, matter-crossed
  Y_bm/Y_em and galaxy-crossed Y_gb/Y_ge; from ``dsigma_lensing_analysis.npz``.
- F5 ``fig5_data_fgas.png``: the measured f_gas of the five DESI samples
  (lensing v2.1), observed and beam-compensated; from the updated data
  release of the f_gas paper (DESIxHSC-Lensing
  ``zenodo_record_version2/measurements_*.csv``).
- F6 ``fig6_weighting_sims.png``: C_F(R) and the window term W_F(R) of the
  SHAM samples, unweighted and weighted by M*^(2/3) (with and without the
  floor); from ``dsigma_lensing_analysis.npz``.

- F7 ``fig7_weighting_data.png``: weighted over unweighted in the data (kSZ
  gain, lensing gain, f_gas shift; the figure data of DESIxHSC-Lensing
  ``docs/lensing_mstarweight.md``) against the simulated bands; bands from
  ``dsigma_lensing_analysis.npz``.

Each figure's known-answer check (a number quoted in a record) is printed and
written, with the plotted values at 1' and 6', to
``paper_outline_figures.txt`` next to the figures. The script stops at the first
failed check; the text file is still written, headed FAILED.

Usage
-----
    cd scripts/
    python cross_corr/plot_paper_outline.py
"""

import argparse
import io
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'cm', 'text.usetex': False,
    'font.size': 11, 'axes.titlesize': 11, 'axes.labelsize': 11,
    'legend.fontsize': 8,
})

#: run label -> (calibration file stem, Round 3A key, colour)
RUNS = {
    'TNG300-1': ('TNG300-1', 'TNG300-1', '0.2'),
    'FLA fid': ('L1_m9_fiducial', 'L1_m9_fiducial', 'C0'),
    'FLA Jet': ('L1_m9_Jet_fgas-4sigma', 'L1_m9_Jet_fgas-4sigma', 'C1'),
    'FLA fgas-8σ': ('L1_m9_fgas-8sigma', 'L1_m9_fgas-8sigma', 'C3'),
}

#: slice label -> (TNG300-1 snapshot, FLAMINGO snapshot, SHAM number density, title);
#: the snapshots and density are checked against each calibration file's metadata
SLICES = {
    'z026': (80, 71, 1e-3, r'$z\approx0.26/0.30$ (TNG 80, FLAMINGO 71), $n=10^{-3}$'),
    'z05': (67, 67, 5e-4, r'$z\approx0.5$ (snapshot 67), $n=5\times10^{-4}$'),
    'z075': (57, 62, 5e-4, r'$z\approx0.75$ (TNG 57, FLAMINGO 62), $n=5\times10^{-4}$'),
    'z10': (50, 57, 5e-4, r'$z\approx1.0$ (TNG 50, FLAMINGO 57), $n=5\times10^{-4}$'),
}

FILT = 'DSigma_lensing'  # the v2 filter

#: C_T,b at 1', z ~ 0.5 (dsigma_lensing_record.md, "The calibration factor")
C1_REF = {'TNG300-1': 1.164, 'FLA fid': 1.121, 'FLA Jet': 1.148, 'FLA fgas-8σ': 1.155}

#: the split at 1' (baryons, Convention T): C_F, W_F, M_F (dsigma_lensing_record.md, "The split")
SPLIT_REF = {
    'z05': {'TNG300-1': (1.164, 1.044, 1.115), 'FLA fid': (1.121, 1.057, 1.061),
            'FLA Jet': (1.148, 1.055, 1.088), 'FLA fgas-8σ': (1.155, 1.046, 1.104)},
    'z026': {'TNG300-1': (1.254, 1.079, 1.162), 'FLA fid': (1.105, 1.052, 1.050),
             'FLA Jet': (1.082, 1.048, 1.032), 'FLA fgas-8σ': (1.066, 1.026, 1.039)},
}

#: matter-crossed Y_bm/Y_em: (1', 6') at z ~ 0.5 and 1' at z ~ 0.26/0.30
#: (dsigma_lensing_record.md, "Electrons to baryons")
EB_REF = {
    'z05': {'TNG300-1': (1.223, 1.032), 'FLA fid': (1.693, 1.075),
            'FLA Jet': (1.785, 1.088), 'FLA fgas-8σ': (2.162, 1.106)},
    'z026': {'TNG300-1': (1.503,), 'FLA fid': (2.325,), 'FLA Jet': (2.520,), 'FLA fgas-8σ': (3.210,)},
}

TOL_3DP = 6e-4  # a value quoted to three decimals, allowing for its rounding

#: the five DESI samples of the f_gas paper: label -> (release file stem, colour)
SAMPLES = {
    'BGS': ('BGS', 'C2'),
    'LRG bin 1': ('LRG_bin1', 'C0'),
    'LRG bin 2': ('LRG_bin2', 'C1'),
    'LRG bin 3': ('LRG_bin3', 'C3'),
    'LRG bin 4': ('LRG_bin4', 'C4'),
}

R_DATA = (1.0, 6.0)  # arcmin, the data's aperture range
R_PLOT = (0.7, 6.3)  # arcmin, the x range of the aperture panels


def check(name, ok, detail):
    """Print a known-answer check and stop if it fails."""
    print(f'  [{"PASS" if ok else "FAIL"}] {name}: {detail}')
    if not ok:
        raise SystemExit(f'known-answer check failed: {name}')


def index_at(r, value):
    """Index of the aperture *value* in *r*; stops if it is not on the grid."""
    i = int(np.argmin(np.abs(r - value)))
    if not np.isclose(r[i], value):
        raise SystemExit(f'aperture {value} not on the grid {r}')
    return i


def load_calibration(cal_dir, run_stem, slice_):
    """Load one calibration file and check its snapshot and SHAM density against SLICES."""
    tng_snap, fla_snap, n_target, _ = SLICES[slice_]
    snap = tng_snap if run_stem == 'TNG300-1' else fla_snap
    d = np.load(Path(cal_dir) / f'calibration_{run_stem}_{snap}_yz.npz')
    if int(d['meta_snapshot']) != snap or not np.isclose(float(d['meta_abundance_target']), n_target):
        raise SystemExit(f'calibration_{run_stem}_{snap}: metadata snapshot {d["meta_snapshot"]}, '
                         f'density {d["meta_abundance_target"]} do not match SLICES[{slice_}]')
    if 'meta_reg_pass' not in d.files or not bool(d['meta_reg_pass']):
        raise SystemExit(f'calibration_{run_stem}_{snap} failed its regression check against the committed v1 file')
    return d


def fig1_calibration(cal_dir, out_dir):
    """F1: C(R) for the v2 filter at the four slices, Convention T."""
    print(f'\nF1: calibration factor C(R), v2 filter ({FILT})')
    # Known answer: C_T,b at 1', z ~ 0.5, as quoted in the record.
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    for ax, slice_ in zip(axes, SLICES):
        print(f'  {slice_}:')
        max_ct = 0.0
        for label, (stem, _, colour) in RUNS.items():
            d = load_calibration(cal_dir, stem, slice_)
            r = d['radii']
            c_t, e_t = d[f'C_t_b_{FILT}'], d[f'C_terr_b_{FILT}']
            c_c = d[f'C_b_{FILT}']
            ce_t = d[f'C_t_e_{FILT}']
            ax.plot(r, c_t, '-', color=colour, label=label)
            ax.fill_between(r, c_t - e_t, c_t + e_t, color=colour, alpha=0.25, lw=0)
            ax.plot(r, ce_t, '--', color=colour, lw=1)
            max_ct = max(max_ct, np.max(np.abs(c_t - c_c)))
            i1, i6 = index_at(r, 1.0), index_at(r, 6.0)
            print(f'    {label:12s} z={float(d["meta_redshift"]):.4f}  C_T,b(1\')={c_t[i1]:.3f}±{e_t[i1]:.3f}  '
                  f'C_T,b(6\')={c_t[i6]:.3f}  C_T,e(1\')={ce_t[i1]:.3f}  C_C,b(1\')={c_c[i1]:.3f}')
            if slice_ == 'z05':
                check(f'C_T,b(1\') {label}', abs(c_t[i1] - C1_REF[label]) <= TOL_3DP,
                      f'{c_t[i1]:.4f} against {C1_REF[label]} (record)')
        print(f'    max |C_T - C_C| (baryons, 1\'-6\') over the runs: {max_ct:.4f}')
        ax.axhline(1.0, color='0.5', lw=0.8)
        ax.set_title(SLICES[slice_][3], fontsize=9)
        ax.set_xlabel(r'$R$ [arcmin]')
        ax.set_xlim(*R_PLOT)
    axes[0].set_ylabel(r'$C^{\rm T}_{\mathcal{F}}(R)=Y_{bt}Y_{gt}/(Y_{tt}Y_{gb})$')
    axes[0].legend(loc='upper right', frameon=False)
    proxies = [axes[1].plot([], [], 'k-', label='baryons $b$')[0],
               axes[1].plot([], [], 'k--', lw=1, label='electrons $e$')[0]]
    axes[1].legend(handles=proxies, loc='upper right', frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / 'fig1_calibration_C.png', dpi=150)
    plt.close(fig)


def fig2_ck_split(v2_dir, out_dir):
    """F2: C(k) of the fiducial sample (Convention C, no filter) with the response range of the v2 filter at 1',
    and the split C_F = W_F M_F (Convention T, baryons)."""
    print(f'\nF2: C(k) (Convention C) and the window/mediation split (Convention T), v2 filter ({FILT})')
    d = np.load(Path(v2_dir) / 'dsigma_lensing_analysis.npz')
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for row, slice_ in enumerate(('z05', 'z026')):
        lo, hi = d[f'range1__{slice_}']
        ax_k, ax_r = axes[row]
        ax_k.axvspan(lo, hi, color='0.93', zorder=0)
        for label, (_, key, colour) in RUNS.items():
            k = d[f'Ck__{slice_}__{key}__k']
            c = d[f'Ck__{slice_}__{key}__fid']
            ax_k.plot(k, c, '-', color=colour, label=label)
            r = d[f'split__{slice_}__{key}__b__T__axis']
            i1 = index_at(r, 1.0)
            w = d[f'split__{slice_}__{key}__b__T__W']
            m = d[f'split__{slice_}__{key}__b__T__M']
            cf = d[f'split__{slice_}__{key}__b__T__C']
            ax_r.plot(r, m, '-', color=colour)
            ax_r.plot(r, w, '--', color=colour, lw=1)
            sel = (k >= lo) & (k <= hi)
            print(f'  {slice_} {label:12s} C(k) over [{lo:.2f}, {hi:.2f}] h/Mpc: {c[sel].min():.3f}-{c[sel].max():.3f} '
                  f'(median {np.median(c[sel]):.3f});  at 1\', Convention T: C_F={cf[i1]:.3f} W={w[i1]:.3f} '
                  f'M={m[i1]:.3f}')
            got = (float(cf[i1]), float(w[i1]), float(m[i1]))
            check(f'split at 1\' ({slice_}, {label})',
                  all(abs(g - ref) <= TOL_3DP for g, ref in zip(got, SPLIT_REF[slice_][label])),
                  f'C, W, M = {got[0]:.4f}, {got[1]:.4f}, {got[2]:.4f} against {SPLIT_REF[slice_][label]} (record)')
        ax_k.axhline(1.0, color='0.5', lw=0.8)
        ax_k.set_xscale('log')
        ax_k.set_xlim(0.1, 20.0)
        ax_k.set_ylim(0.9, 1.4)
        ax_k.set_ylabel(r'$C(k)=P_{bm}P_{gm}/(P_{mm}P_{gb})$')
        ax_k.set_title(SLICES[slice_][3] + ', Convention C', fontsize=9)
        ax_r.axhline(1.0, color='0.5', lw=0.8)
        ax_r.set_xlim(*R_PLOT)
        ax_r.set_ylabel(r'$M_{\mathcal{F}}$ (solid), $W_{\mathcal{F}}$ (dashed)')
        ax_r.set_title(r'split $C_{\mathcal{F}}=W_{\mathcal{F}}M_{\mathcal{F}}$, Convention T', fontsize=9)
    axes[1, 0].set_xlabel(r'$k$ [$h\,$Mpc$^{-1}$]')
    axes[1, 1].set_xlabel(r'$R$ [arcmin]')
    axes[0, 0].legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / 'fig2_Ck_split.png', dpi=150)
    plt.close(fig)


def fig4_electrons_baryons(v2_dir, out_dir):
    """F4: the electron-to-baryon step, matter-crossed and galaxy-crossed."""
    print(f'\nF4: electrons against baryons, v2 filter ({FILT})')
    d = np.load(Path(v2_dir) / 'dsigma_lensing_analysis.npz')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, slice_ in zip(axes, ('z05', 'z026')):
        for label, (_, key, colour) in RUNS.items():
            r = d[f'eb__{slice_}__{key}__radii']
            mat, err = d[f'eb__{slice_}__{key}__matter'], d[f'eb__{slice_}__{key}__matter_err']
            gal = d[f'eb__{slice_}__{key}__galaxy']
            tot = d[f'eb__{slice_}__{key}__total']
            ax.plot(r, mat, '-', color=colour, label=label)
            ax.fill_between(r, mat - err, mat + err, color=colour, alpha=0.25, lw=0)
            ax.plot(r, gal, ':', color=colour, lw=1)
            radii_ref = (1.0, 6.0)[:len(EB_REF[slice_][label])]
            got = [float(mat[index_at(r, x)]) for x in radii_ref]
            print(f'  {slice_} {label:12s} Y_bm/Y_em: 1\' {got[0]:.3f}, 6\' {mat[index_at(r, 6.0)]:.3f};  '
                  f'Y_bt/Y_et: 1\' {tot[index_at(r, 1.0)]:.3f};  Y_gb/Y_ge: 1\' {gal[index_at(r, 1.0)]:.3f}')
            check(f'Y_bm/Y_em at {radii_ref} ({slice_}, {label})',
                  all(abs(g - ref) <= TOL_3DP for g, ref in zip(got, EB_REF[slice_][label])),
                  f'{[round(g, 4) for g in got]} against {EB_REF[slice_][label]} (record)')
        ax.axhline(1.0, color='0.5', lw=0.8)
        ax.set_xlim(*R_PLOT)
        ax.set_xlabel(r'$R$ [arcmin]')
        ax.set_title(SLICES[slice_][3], fontsize=9)
    axes[0].set_ylabel(r'$Y_{bm}/Y_{em}$ (solid), $Y_{gb}/Y_{ge}$ (dotted)')
    axes[0].legend(loc='upper right', frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / 'fig4_electrons_baryons.png', dpi=150)
    plt.close(fig)


def fig6_weighting_sims(v2_dir, out_dir):
    """F6: C_F(R) and W_F(R) of the SHAM samples, unweighted and M*^(2/3)-weighted (Convention C)."""
    print(f'\nF6: the stellar-mass weighting in the simulations, v2 filter ({FILT}), Convention C')
    d = np.load(Path(v2_dir) / 'dsigma_lensing_analysis.npz')
    panels = (('z05', 'fid', r'$z\approx0.5$, $n=5\times10^{-4}$'), ('z05', 'alt', r'$z\approx0.5$, $n=10^{-3}$'),
              ('z026', 'fid', r'$z\approx0.26/0.30$, $n=10^{-3}$'),
              ('z026', 'alt', r'$z\approx0.26/0.30$, $n=5\times10^{-4}$'))
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True, sharey='row')
    for col, (slice_, base, title) in enumerate(panels):
        for label, (_, key, colour) in RUNS.items():
            pre = f'w__{slice_}__{base}'
            r = d[f'{pre}__ms23__{key}__radii']
            i1 = index_at(r, 1.0)
            for row, q in enumerate('CW'):
                ax = axes[row, col]
                ax.plot(r, d[f'{pre}__ms23__{key}__{q}0'], '--', color=colour, lw=1)
                ax.plot(r, d[f'{pre}__ms23__{key}__{q}w'], '-', color=colour, label=label)
                ax.plot(r, d[f'{pre}__ms23f10__{key}__{q}w'], ':', color=colour, lw=1.2)
            c0, cw = d[f'{pre}__ms23__{key}__C0'][i1], d[f'{pre}__ms23__{key}__Cw'][i1]
            w0, ww = d[f'{pre}__ms23__{key}__W0'][i1], d[f'{pre}__ms23__{key}__Ww'][i1]
            m0, mw = d[f'{pre}__ms23__{key}__M0'][i1], d[f'{pre}__ms23__{key}__Mw'][i1]
            print(f'  {slice_} {base} {label:12s} at 1\': C_F {c0:.3f} -> {cw:.3f}, W {w0:.3f} -> {ww:.3f}, '
                  f'M {m0:.3f} -> {mw:.3f};  r_raw_gm {float(d[f"{pre}__ms23__{key}__r_raw0"]):.3f} -> '
                  f'{float(d[f"{pre}__ms23__{key}__r_raww"]):.3f}')
            # Known answer: the split is exact, C = W M, for both samples.
            check(f'C = W M ({slice_}, {base}, {label})',
                  abs(c0 - w0 * m0) < 1e-9 and abs(cw - ww * mw) < 1e-9, f'{c0 - w0 * m0:.1e}, {cw - ww * mw:.1e}')
        axes[0, col].set_title(title, fontsize=9)
        axes[1, col].set_xlabel(r'$R$ [arcmin]')
        for row in (0, 1):
            axes[row, col].axhline(1.0, color='0.5', lw=0.8)
            axes[row, col].set_xlim(*R_PLOT)
    axes[0, 0].set_ylabel(r'$C_{\mathcal{F}}(R)$')
    axes[1, 0].set_ylabel(r'window term $W_{\mathcal{F}}(R)$')
    axes[0, 0].legend(loc='upper right', frameon=False)
    proxies = [axes[0, 1].plot([], [], 'k--', lw=1, label='unweighted')[0],
               axes[0, 1].plot([], [], 'k-', label=r'$M_*^{2/3}$')[0],
               axes[0, 1].plot([], [], 'k:', lw=1.2, label=r'$M_*^{2/3}+M_{\min}^{2/3}$')[0]]
    axes[0, 1].legend(handles=proxies, loc='upper right', frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / 'fig6_weighting_sims.png', dpi=150)
    plt.close(fig)


def fig7_weighting_data(v2_dir, lw_data, out_dir):
    """F7: weighted over unweighted, the data against the simulated bands (v2 filter on both sides)."""
    print(f'\nF7: the stellar-mass weighting, data against simulations (v2 filter {FILT} on both sides)')
    d = np.load(Path(v2_dir) / 'dsigma_lensing_analysis.npz')
    # Figure data of the measurement: "<sample> <weighting> <quantity> <R> <value> <sigma>" per line.
    data = {}
    for line in Path(lw_data).read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        *name, lab, q, r, v, sig = line.split()
        data.setdefault((' '.join(name), lab, q), []).append((float(r), float(v), float(sig)))
    data = {k: np.array(v).T for k, v in data.items()}
    # Known answer: the 1' gains of DESIxHSC-Lensing docs/lensing_mstarweight.md, section 4 table.
    for key, ref in ((('BGS', 'p0p67', 'gL'), 1.493), (('BGS', 'p0p67', 'gK'), 1.414),
                     (('LRG bin 1', 'p0p67', 'gL'), 1.189), (('LRG bin 1', 'p0p67', 'gK'), 1.177)):
        check(f'data {key[2]} at 1\' ({key[0]}, M*^(2/3))', abs(data[key][1][0] - ref) <= TOL_3DP,
              f'{data[key][1][0]:.4f} against {ref} (lensing_mstarweight.md)')
    stacks = ('BGS', 'LRG bin 1', 'LRG bin 2', 'LRG bin 3', 'LRG bin 4')
    sim_slice = {'BGS': 'z026', 'LRG bin 1': 'z05'}
    weighted = {'p0p67': ('ms23', '#D55E00', r'$M_*^{2/3}$'),
                'p0p67_floor10': ('ms23f10', '#0072B2', r'$M_*^{2/3}+M_{\min}^{2/3}$')}
    rows = (('gK', 'gain_e', 'kSZ gain', 'kSZ gain'), ('gL', 'gain_t', 'lensing gain', 'lensing gain'),
            ('S', 'shift', r'$f_{\rm gas}$ shift', 'f_gas shift'))
    fig, axes = plt.subplots(3, len(stacks), figsize=(3.2 * len(stacks), 8), sharex=True, sharey='row')
    for j, name in enumerate(stacks):
        for i, (q, simq, ylab, plain) in enumerate(rows):
            ax = axes[i, j]
            ax.axhline(1, color='0.6', lw=1)
            for k, (lab, (wgt, colour, legend)) in enumerate(weighted.items()):
                r, v, sig = data[(name, lab, q)]
                ax.errorbar(r * (1 + 0.012 * (2 * k - 1)), v, sig, fmt='o', ms=4, lw=1.2, color=colour,
                            label=legend if (i, j) == (0, 0) else None)
                if name not in sim_slice:
                    continue
                z = sim_slice[name]
                vals = np.array([d[f'w__{z}__{base}__{wgt}__{key}__{simq}'] for base in ('fid', 'alt')
                                 for _, key, _ in RUNS.values()])
                rs = d[f'w__{z}__fid__{wgt}__{RUNS["TNG300-1"][1]}__radii']
                lo, hi = vals.min(0), vals.max(0)
                ax.fill_between(rs, lo, hi, color=colour, alpha=0.15, lw=0,
                                label=f'sims {z}, {legend}' if i == 2 else None)
                i1, i6 = index_at(rs, 1.0), index_at(rs, 6.0)
                line = (f'  {name:9s} {lab:14s} {plain:12s} sims 1\' {lo[i1]:.3f}-{hi[i1]:.3f} (data {v[0]:.3f} ± '
                        f'{sig[0]:.3f}), 6\' {lo[i6]:.3f}-{hi[i6]:.3f} (data {v[-1]:.3f} ± {sig[-1]:.3f})')
                if q == 'S':
                    lo_d, hi_d = np.interp(r, rs, lo), np.interp(r, rs, hi)
                    dist = np.where(v < lo_d, (v - lo_d) / sig, np.where(v > hi_d, (v - hi_d) / sig, 0.0))
                    line += (f';  band mean over 1\'-6\' {np.mean(0.5 * (lo_d + hi_d)):.3f};  data - band in σ per '
                             f'aperture: ' + ' '.join(f'{x:+.1f}' for x in dist))
                print(line)
            if i == 0:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 2:
                ax.set_xlabel(r'$R$ [arcmin]')
                if name in sim_slice:
                    ax.legend(fontsize=7, loc='upper right', frameon=False)
    axes[0, 0].legend(fontsize=8, frameon=False)
    axes[0, 0].set_ylim(0.6, 2.0)
    axes[1, 0].set_ylim(0.6, 2.0)
    axes[2, 0].set_ylim(0.5, 1.6)
    fig.suptitle('Weighted / unweighted (same objects): kSZ, lensing and their ratio; bands: the simulated SHAM '
                 'samples; v2 filter (DSigma_lensing) on both sides', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / 'fig7_weighting_data.png', dpi=150)
    plt.close(fig)


def fig3_backreaction(r3_dir, out_dir):
    """F3: back-reaction B(k) and the suppression chain at z ~ 0.5 (3D)."""
    print('\nF3: back-reaction and suppression, z ~ 0.5 (3D spectra)')
    d = np.load(Path(r3_dir) / 'stage4_backreaction.npz')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    b_all = []
    for label, (_, _, colour) in RUNS.items():
        k = d[f'{label}__k']
        sel = (k > 0) & (k <= min(float(d[f'{label}__k_nyq']), 10.0))
        axes[0].plot(k[sel], d[f'{label}__B'][sel], '-', color=colour, label=label)
        axes[1].plot(k[sel], d[f'{label}__S_true'][sel], '-', color=colour, label=label)
        axes[1].plot(k[sel], d[f'{label}__S_model'][sel], '--', color=colour, lw=1)
        rng = (k >= 0.5) & (k <= 7.0)
        b_all.append(d[f'{label}__B'][rng])
        i5 = np.argmin(abs(k - 5.0))
        print(f'  {label:12s} B over 0.5-7 h/Mpc: {d[f"{label}__B"][rng].min():.3f}-{d[f"{label}__B"][rng].max():.3f};  '
              f'S_true(k=5) {d[f"{label}__S_true"][i5]:.3f}, (f_m+f_b x)^2(k=5) {d[f"{label}__S_model"][i5]:.3f}')
    b_all = np.concatenate(b_all)
    check('B(k) = 0.975-1.018 over 0.5-7 h/Mpc (D-21)',
          abs(b_all.min() - 0.975) < 0.001 and abs(b_all.max() - 1.018) < 0.001,
          f'{b_all.min():.4f}-{b_all.max():.4f}')
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xlabel(r'$k$ [$h\,$Mpc$^{-1}$]')
        ax.axhline(1.0, color='0.5', lw=0.8)
    axes[0].axvspan(0.5, 7.0, color='0.93', zorder=0)
    axes[0].set_ylabel(r'$B(k)=P_{mm}^{\rm hydro}/P^{\rm DMO}$')
    axes[0].set_ylim(0.95, 1.05)
    axes[0].legend(loc='lower left', frameon=False)
    axes[1].set_ylabel(r'$S(k)$: $P_{tt}^{\rm hydro}/P^{\rm DMO}$ (solid), $(f_m+f_bx)^2$ (dashed)')
    axes[1].set_ylim(0.75, 1.02)
    fig.tight_layout()
    fig.savefig(out_dir / 'fig3_backreaction.png', dpi=150)
    plt.close(fig)


def fig5_data_fgas(release_dir, out_dir):
    """F5: the measured f_gas of the five samples, observed and beam-compensated."""
    print('\nF5: the measured f_gas (lensing v2.1 over the unweighted kSZ, i.e. f_gas v2.1; v2 filter DSigma_lensing), '
          'from the data release')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    offsets = np.linspace(-0.08, 0.08, len(SAMPLES))
    for off, (label, (stem, colour)) in zip(offsets, SAMPLES.items()):
        t = pd.read_csv(Path(release_dir) / f'measurements_{stem}.csv')
        th = t['theta_arcmin'].values
        axes[0].errorbar(th + off, t['fgas_obs'], t['fgas_obs_err'], fmt='o', ms=3.5, color=colour,
                         capsize=0, label=label)
        line = f'  {label:10s} f_gas^obs at 1\': {t["fgas_obs"].iloc[0]:.3f} ± {t["fgas_obs_err"].iloc[0]:.3f}'
        if 'fgas' in t.columns:
            axes[1].errorbar(th + off, t['fgas'], t['fgas_err'], fmt='o', ms=3.5, color=colour,
                             capsize=0, label=label)
            line += (f';  beam-compensated f_gas at 1\', 6\': {t["fgas"].iloc[0]:.3f} ± {t["fgas_err"].iloc[0]:.3f}, '
                     f'{t["fgas"].iloc[-1]:.3f} ± {t["fgas_err"].iloc[-1]:.3f}')
        print(line)
        if label == 'LRG bin 1':
            check('beam-compensated f_gas(1\') LRG bin 1 = 0.155 (paper ledger S.f.LRG bin 1)',
                  abs(t['fgas'].iloc[0] - 0.155) <= TOL_3DP, f'{t["fgas"].iloc[0]:.4f}')
        if label == 'BGS':
            check('beam-compensated f_gas(1\') BGS = 0.158 (paper ledger S.f.BGS)',
                  abs(t['fgas'].iloc[0] - 0.158) <= TOL_3DP, f'{t["fgas"].iloc[0]:.4f}')
    axes[0].set_ylabel(r'$f_{\rm gas}^{\rm obs}$ (beam-convolved; $f=1$ is $\Omega_b/\Omega_m$)')
    axes[0].set_ylim(-0.2, 1.1)
    axes[1].set_ylabel(r'$f_{\rm gas}=C_{\rm beam}f_{\rm gas}^{\rm obs}$')
    axes[1].set_ylim(0.0, 1.2)
    for ax in axes:
        ax.axhline(1.0, color='0.5', lw=0.8, ls=':')
        ax.axhline(0.0, color='0.5', lw=0.8)
        ax.set_xlabel(r'$R$ [arcmin]')
        ax.legend(loc='upper left', frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / 'fig5_data_fgas.png', dpi=150)
    plt.close(fig)


def main(v2_dir, r3_dir, release_dir, lw_data, fig_root):
    """Make F1-F7 and write the numbers they show."""
    now = datetime.now()
    out_dir = Path(fig_root) / now.strftime('%Y-%m') / now.strftime('%m-%d') / 'paper_outline'
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    completed = False
    try:
        with redirect_stdout(buf):
            print(f'plot_paper_outline.py, {now:%Y-%m-%d %H:%M}')
            fig1_calibration(v2_dir, out_dir)
            fig2_ck_split(v2_dir, out_dir)
            fig3_backreaction(r3_dir, out_dir)
            fig4_electrons_baryons(v2_dir, out_dir)
            fig5_data_fgas(release_dir, out_dir)
            fig6_weighting_sims(v2_dir, out_dir)
            fig7_weighting_data(v2_dir, lw_data, out_dir)
        completed = True
    finally:
        text = buf.getvalue()
        if not completed:
            text = ('FAILED: the run stopped before the end; the figures in this folder may be a mix of this run '
                    'and an earlier one.\n' + text)
        print(text)
        (out_dir / 'paper_outline_figures.txt').write_text(text)
    print(f'Figures and numbers written to {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Figures F1-F7 of the cross_corr paper outline.')
    parser.add_argument('--v2-dir', default='../data/cross_corr_C/dsigma_lensing/')
    parser.add_argument('--r3-dir', default='../data/cross_corr_C/round3a/')
    parser.add_argument('--release-dir',
                        default=str(Path.home() / 'projects/DESIxHSC-Lensing/zenodo_record_version2'))
    parser.add_argument('--lw-data',
                        default=str(Path.home() / 'projects/DESIxHSC-Lensing/figures/2026-12/12-04/'
                                    'mstarweight_lensing/mstarweight_gains_fgas_shift_data.txt'))
    parser.add_argument('--fig-root', default='../figures/')
    args = parser.parse_args()
    main(args.v2_dir, args.r3_dir, args.release_dir, args.lw_data, args.fig_root)
