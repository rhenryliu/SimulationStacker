"""make_fgas_satellites.py
========================
Unbound gas paper, Sec. IV D (Fig. 7; the z ~ 0.26 version in Appendix A):
how much the satellite galaxies of the SHAM samples move the gas fraction
measured by combining the kSZ effect with galaxy-galaxy lensing.

For each simulation the SHAM sample of the data comparisons (Figs. 5 and 6:
stellar-mass abundance matching at ``stack.halo_abundance_target``, parents
below ``stack.halo_mass_upper``, selected as ``stack_on_array`` does it,
``halo_stats.select_sample``) is stacked galaxy by galaxy on the ionized-gas
and total-matter maps with the v2 filter (``DSigma_lensing``, the lensing-bin
average of Delta Sigma), on unconvolved maps of ``stack.pixel_size`` arcmin
without stamps, as the simulation curves of the beam-compensated comparison.
Each galaxy is a central (the subhalo with the largest ``SubhaloMass`` of its
FoF group, the rule of ``make_fgas_profiles._print_selection_stats``) or a
satellite. The figure shows

    f_gas = <Delta Sigma_ion> / <Delta Sigma_tot> / (Omega_b / Omega_m)

for the centrals only (left) and for the whole sample (right), and the
difference, whole sample minus centrals only (bottom), with errors from a
paired bootstrap over the host FoF groups of the galaxies
against the +-1 sigma band of the measurement (``plot.data_path``, a CSV with
``theta_arcmin`` and ``fgas_err`` columns, e.g. the DESIxHSC-Lensing release's
measurements_<sample>.csv).

For each satellite fraction f in ``plot.report_fsat`` the mix
(1 - f) <.>_cen + f <.>_sat, applied to the numerator and the denominator
separately, is reported in the summary (not drawn). For the whole sample and
each mix, the summary and the profiles npz also give the relative changes
against centrals only of the numerator, the denominator and the ratio,
<Delta Sigma_ion> / <Delta Sigma_ion>_cen - 1 (``ion_change``), the same for
Delta Sigma_tot (``tot_change``) and f_gas / f_gas,cen - 1 (``ratio_change``),
with errors from the same bootstrap.

A SIMBA entry with ``ea_correction: true`` stacks the ionized gas built from
the corrected electron abundances ('_eacorr' maps).

Caching: the per-galaxy profiles of each simulation and map are saved under
``stack.cache_dir`` and reused when the settings they were made with match.
Outputs, in ``<fig_path>/<YYYY-MM>/<MM-DD>/``: ``<fig_name>.<ext>``,
``<fig_name>_profiles.npz`` (every curve and error, the sample sizes and the
satellite fractions) and ``<fig_name>_summary.txt``. ``plot.check_against``
(a profiles npz of simulated_dsigma_ratio_masked.py on the same samples)
compares the whole-sample ratio with that file's unmasked column.

Run from the scripts/ directory:
    python unbound_gas/make_fgas_satellites.py -p configs/unbound_gas/dsigma_lensing/fgas_satellites_z05.yaml --workers 8
    # redraw from the profiles of an earlier run, no stacking:
    python unbound_gas/make_fgas_satellites.py -p ... --from-npz <..._profiles.npz>
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Patch

sys.path.append('../src/')
from stacker import SimulationStacker  # type: ignore  # noqa: E402
from utils import flamingo_label  # type: ignore  # noqa: E402

# Sibling modules in this directory (after the '../src/' append above).
from halo_stats import select_sample  # noqa: E402
from make_fgas_profiles import (_COLOURMAPS, _FLAMINGO_COLOURS,  # noqa: E402
                                _TNG_REFERENCE_ORDER)

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern", "CMU Serif", "DejaVu Serif"],
    "text.usetex": True,
    "font.size": 22,
    "axes.labelsize": 24,
    "axes.titlesize": 21,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 18,
})

# Omega_b fallbacks for headers that do not store it (as make_fgas_profiles.py).
_OMEGA_B_FALLBACK = {'IllustrisTNG': 0.0456, 'SIMBA': 0.048, 'FLAMINGO': 0.0486}


def sim_key(sim_type, sim):
    """Key of a simulation in the profiles npz, as the other unbound-gas figure scripts."""
    return '/'.join([sim_type, sim['name']] + ([sim['feedback']] if sim.get('feedback') else []))


def sim_label(sim_type, sim):
    """TeX legend label (paper names)."""
    if sim_type == 'SIMBA':
        return 'SIMBA-100' if sim['name'] == 'm100n1024' else rf"SIMBA-50 {sim['feedback']}"
    if sim_type == 'FLAMINGO':
        return flamingo_label(sim['feedback'])
    return sim['name']


def sim_colour(sim_type, sim):
    """Colour of a simulation, as Fig. 7 of make_fgas_profiles.py draws it."""
    if sim_type == 'IllustrisTNG':
        cmap = matplotlib.colormaps[_COLOURMAPS['IllustrisTNG']]
        return cmap(np.linspace(0.2, 0.85, len(_TNG_REFERENCE_ORDER)))[
            _TNG_REFERENCE_ORDER.index(sim['name'])]
    if sim_type == 'SIMBA':
        return matplotlib.colormaps[_COLOURMAPS['SIMBA']](np.linspace(0.2, 0.85, 6))[-1]
    return _FLAMINGO_COLOURS[sim['feedback']]


def make_stacker(sim_type, sim, z):
    """The simulation, and its Omega_b / Omega_m."""
    kw = dict(z=z, simType=sim_type)
    if sim.get('feedback'):
        kw['feedback'] = sim['feedback']
    if sim_type == 'SIMBA':
        kw['ea_correction'] = bool(sim.get('ea_correction', False))
    st = SimulationStacker(sim['name'], sim['snapshot'], **kw)
    omega_b = st.header.get('OmegaBaryon', _OMEGA_B_FALLBACK[sim_type])
    return st, omega_b / st.header['Omega0']


def stack_task(task):
    """Per-galaxy Delta Sigma profiles of one simulation and map, cached.

    Runs in a worker process, so it takes and returns plain data.

    Args:
        task (dict): 'sim_type', 'sim', 'z', 'p_type', 'params' and 'cache_dir'.

    Returns:
        dict: 'key', 'p_type', 'path' (the cache file).
    """
    sim_type, sim, z, p_type, p = (task[k] for k in ('sim_type', 'sim', 'z', 'p_type', 'params'))
    key = sim_key(sim_type, sim)
    ea = bool(sim.get('ea_correction', False)) and sim_type == 'SIMBA' and p_type == 'ionized_gas'
    settings = dict(key=key, snapshot=sim['snapshot'], z=z, p_type=p_type, ea_correction=ea,
                    filter='DSigma_lensing', projection=p['projection'], pixel_size=p['pixel_size'],
                    min_radius=p['min_radius'], max_radius=p['max_radius'], num_radii=p['num_radii'],
                    halo_abundance_target=p['halo_abundance_target'],
                    halo_mass_upper=p['halo_mass_upper'])
    out = Path(task['cache_dir']) / f"{key.replace('/', '_')}_{p_type}{'_eacorr' if ea else ''}.npz"
    t0 = time.time()
    st, norm = make_stacker(sim_type, sim, z)
    haloes, subs = st.loadHalos(), st.loadSubHalos()
    mask = select_sample(st, use_subhalos=True, halo_abundance_target=p['halo_abundance_target'],
                         halo_mass_upper=p['halo_mass_upper'], haloes=haloes, subhalos=subs)
    grp = np.asarray(subs['SubhaloGrNr'], dtype=int)
    if np.any(grp[mask] < 0):
        raise ValueError(f'{key}: selected subhaloes without a FoF group')
    max_sub = np.zeros(haloes['GroupMass'].shape[0])
    np.maximum.at(max_sub, grp, subs['SubhaloMass'])
    is_central = np.isclose(subs['SubhaloMass'][mask], max_sub[grp[mask]])
    if out.exists():
        # Reused only if stacked with the same settings on the same galaxies and flags.
        with np.load(out) as f:
            same = (json.loads(str(f['settings'])) == settings and 'host_group' in f.files
                    and np.array_equal(f['subhalo_index'], mask)
                    and np.array_equal(f['is_central'], is_central))
        if same:
            print(f'[{key} {p_type}] cached: {out}', flush=True)
            return dict(key=key, p_type=p_type, path=str(out))
        raise ValueError(f'{out} was stacked with other settings or on another sample; '
                         'move it aside first')
    radii, prof = st.stackMap(p_type, filterType='DSigma_lensing', z=z,
                              minRadius=p['min_radius'], maxRadius=p['max_radius'],
                              numRadii=p['num_radii'], radDistance=1.0,
                              projection=p['projection'], save=False, load=True,
                              pixelSize=p['pixel_size'], beamSize=None, use_subhalos=True,
                              halo_abundance_target=p['halo_abundance_target'],
                              halo_mass_upper=p['halo_mass_upper'], halo_mask=mask)
    if prof.shape != (len(radii), len(mask)):
        raise ValueError(f'unexpected profile shape {prof.shape}')
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + '.tmp.npz')
    np.savez(tmp, radii=radii, profiles=prof, subhalo_index=mask, is_central=is_central,
             host_group=grp[mask], omega_b_over_omega_m=norm, settings=json.dumps(settings))
    os.replace(tmp, out)
    print(f'[{key} {p_type}] N = {len(mask)}, f_sat = {1 - is_central.mean():.3f}, '
          f'{(time.time() - t0) / 60:.1f} min -> {out}', flush=True)
    return dict(key=key, p_type=p_type, path=str(out))


def summarise(entries, paths, report_fsat, n_boot, seed):
    """Curves and paired-bootstrap errors of every simulation.

    The bootstrap resamples the host FoF groups of the stacked galaxies (each
    drawn group brings all its galaxies), since a satellite and the central of
    the same host sample the same halo; every curve of a draw uses the same
    groups, so the differences are paired.

    Args:
        entries (list): (sim_type, sim, z) per simulation.
        paths (dict): (key, p_type) -> cache file.
        report_fsat (list): Satellite fractions of the reported mixes.
        n_boot (int): Bootstrap resamples.
        seed (int): Seed of the bootstrap.

    Returns:
        dict: Arrays for the profiles npz.

    Raises:
        ValueError: If the two maps were stacked on different galaxies or radii, or a
            sample has no centrals or no satellites.
    """
    out = {'report_fsat': np.asarray(report_fsat, dtype=float)}
    rng = np.random.default_rng(seed)
    for sim_type, sim, z in entries:
        key = sim_key(sim_type, sim)
        with np.load(paths[(key, 'ionized_gas')]) as f:
            ig = dict(f)
        with np.load(paths[(key, 'total')]) as f:
            tot = dict(f)
        if not (all(np.array_equal(ig[k], tot[k]) for k in ('subhalo_index', 'is_central', 'host_group'))
                and np.allclose(ig['radii'], tot['radii'])
                and np.allclose(ig['radii'], out.get('radii', ig['radii']))):
            raise ValueError(f'{key}: the maps were stacked on different samples or radii')
        norm = float(ig['omega_b_over_omega_m'])
        cen = ig['is_central'].astype(bool)
        P, T = ig['profiles'], tot['profiles']
        nc, ns = int(cen.sum()), int((~cen).sum())
        if nc == 0 or ns == 0:
            raise ValueError(f'{key}: {nc} centrals and {ns} satellites; both are needed')
        _, host = np.unique(ig['host_group'], return_inverse=True)
        n_host = int(host.max()) + 1

        def curves(w):
            """Centrals only, whole sample and each reported mix, for galaxy weights w, then
            the relative changes of <DSigma_ion> and <DSigma_tot> against centrals only
            (whole sample, then each mix)."""
            wc, ws = w * cen, w * ~cen
            if not (wc.any() and ws.any()):
                raise RuntimeError(f'{key}: bootstrap draw without centrals or satellites')
            pc, tc = P @ wc / wc.sum(), T @ wc / wc.sum()
            ps, ts = P @ ws / ws.sum(), T @ ws / ws.sum()
            f_cen = pc / tc / norm
            f_all = (P @ w) / (T @ w) / norm
            mixes = [((1 - f) * pc + f * ps) / ((1 - f) * tc + f * ts) / norm for f in report_fsat]
            changes = [P @ w / w.sum() / pc - 1, T @ w / w.sum() / tc - 1]
            for f in report_fsat:
                changes += [((1 - f) * pc + f * ps) / pc - 1, ((1 - f) * tc + f * ts) / tc - 1]
            return [f_cen, f_all] + mixes + changes

        n_mix = len(report_fsat)
        f_cen, f_all, *rest = curves(np.ones(P.shape[1]))
        mixes, changes = rest[:n_mix], rest[n_mix:]
        boot = np.array([curves(np.bincount(rng.integers(0, n_host, n_host),
                                            minlength=n_host)[host].astype(float))
                         for _ in range(n_boot)])  # (n_boot, 2 + n_mix + 2 (1 + n_mix), n_radii)
        out.update({
            'radii': ig['radii'],
            f'{key}/n_cen': nc, f'{key}/n_sat': ns, f'{key}/fsat_natural': ns / (nc + ns),
            f'{key}/n_host': n_host, f'{key}/omega_b_over_omega_m': norm,
            f'{key}/fgas_cen': f_cen, f'{key}/err_cen': boot[:, 0].std(0),
            f'{key}/fgas_all': f_all, f'{key}/err_all': boot[:, 1].std(0),
            f'{key}/diff': f_all - f_cen, f'{key}/err_diff': (boot[:, 1] - boot[:, 0]).std(0),
        })
        for j, f in enumerate(report_fsat):
            out[f'{key}/diff_fsat{f:.2f}'] = mixes[j] - f_cen
            out[f'{key}/err_diff_fsat{f:.2f}'] = (boot[:, 2 + j] - boot[:, 0]).std(0)
        # Relative changes against centrals only: whole sample (j = 0), then each mix.
        for j, tag in enumerate([''] + [f'_fsat{f:.2f}' for f in report_fsat]):
            vals = dict(ion_change=changes[2 * j], tot_change=changes[2 * j + 1],
                        ratio_change=([f_all] + mixes)[j] / f_cen - 1)
            draws = dict(ion_change=boot[:, 2 + n_mix + 2 * j], tot_change=boot[:, 3 + n_mix + 2 * j],
                         ratio_change=boot[:, 1 + j] / boot[:, 0] - 1)
            for q in vals:
                out[f'{key}/{q}{tag}'] = vals[q]
                out[f'{key}/err_{q}{tag}'] = draws[q].std(0)
    return out


def load_band(path, radii):
    """The measurement's 1 sigma errors at the stacking radii."""
    d = np.genfromtxt(path, delimiter=',', names=True)
    if not np.allclose(d['theta_arcmin'], radii):
        raise ValueError(f'{path}: radii {d["theta_arcmin"]} differ from the stacks {radii}')
    return d['fgas_err']


def plot(s, entries, plot_cfg, band, out):
    """Centrals only | whole sample on top, their difference underneath."""
    r = s['radii']
    fig = plt.figure(figsize=tuple(plot_cfg.get('figsize', (14.0, 7.5))))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.4, 1], hspace=0.32, wspace=0.05)
    ax_c = fig.add_subplot(gs[0, 0])
    ax_a = fig.add_subplot(gs[0, 1], sharex=ax_c, sharey=ax_c)
    axd = fig.add_subplot(gs[1, :])
    for sim_type, sim, _ in entries:
        key, c = sim_key(sim_type, sim), sim_colour(sim_type, sim)
        ax_c.plot(r, s[f'{key}/fgas_cen'], color=c, lw=2.5, label=sim_label(sim_type, sim))
        ax_a.plot(r, s[f'{key}/fgas_all'], color=c, lw=2.5)
        d, e = s[f'{key}/diff'], s[f'{key}/err_diff']
        axd.plot(r, d, color=c, lw=2.5, marker='o', ms=5)
        axd.fill_between(r, d - e, d + e, color=c, alpha=0.15, lw=0)
    axd.fill_between(r, -band, band, color='0.8', zorder=0, lw=0)
    for a, title in ((ax_c, 'Centrals only'), (ax_a, 'With satellites')):
        a.axhline(1.0, color='k', ls=':', lw=1.5)
        a.set_title(title)
        a.grid(alpha=0.3)
    ax_a.tick_params(labelleft=False)
    ax_c.set_ylabel(r'$f_{\rm gas}(R)\,/\,(\Omega_b/\Omega_m)$')
    ax_c.set_ylim(0.0, 1.05)
    xlim = (r[0] - 0.3, r[-1] + 0.3)
    ax_c.set_xlim(*xlim)
    axd.axhline(0.0, color='k', lw=1)
    dmax = max(np.max(np.abs(s[f'{sim_key(t, sim)}/diff'])) for t, sim, _ in entries)
    ymax = max(float(plot_cfg.get('diff_ylim', 0.1)), 1.15 * dmax)
    axd.set_ylim(-ymax, ymax)  # the band grows beyond it at large R
    axd.set_xlim(*xlim)
    axd.set_ylabel(r'$\Delta f_{\rm gas}$')
    axd.set_xlabel(r'$R$ [arcmin]')
    axd.grid(alpha=0.3)
    axd.text(0.99, 0.93, r'with satellites $-$ centrals only', transform=axd.transAxes,
             ha='right', va='top', fontsize=17)
    handles, labels = ax_c.get_legend_handles_labels()
    ax_a.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False,
                handlelength=1.5, title=plot_cfg.get('legend_title', ''), alignment='left')
    axd.legend(handles=[Patch(color='0.8', label=r'$\pm1\sigma$ data')], loc='upper left',
               bbox_to_anchor=(1.003, 1.0), frameon=False, handlelength=1.5)
    fig.subplots_adjust(left=0.08, right=float(plot_cfg.get('subplots_right', 0.74)), top=0.94, bottom=0.11)
    fig.align_ylabels([ax_c, axd])
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f'Figure: {out}')


def write_summary(s, entries, band, path, config_path, check):
    """Plain-text table of the sample sizes, satellite fractions and differences."""
    r = s['radii']
    lines = [f'Satellites vs centrals, {config_path}', f'radii [arcmin]: {np.round(r, 3).tolist()}',
             'diff = whole sample - centrals only; sigma = the measurement\'s error (plot.data_path)', '']
    lines.append(f"{'simulation':40s} {'N_cen':>7s} {'N_sat':>6s} {'f_sat':>6s} {'f_cen(1)':>8s} "
                 f"{'f_all(1)':>8s} {'max|diff|':>9s} {'at R':>5s} {'max|diff|/sigma':>15s}")
    for sim_type, sim, _ in entries:
        key = sim_key(sim_type, sim)
        d = s[f'{key}/diff']
        i = int(np.argmax(np.abs(d)))
        lines.append(f"{key:40s} {int(s[f'{key}/n_cen']):7d} {int(s[f'{key}/n_sat']):6d} "
                     f"{float(s[f'{key}/fsat_natural']):6.3f} {s[f'{key}/fgas_cen'][0]:8.3f} "
                     f"{s[f'{key}/fgas_all'][0]:8.3f} {abs(d[i]):9.3f} {r[i]:5.2f} "
                     f"{np.max(np.abs(d) / band):15.2f}")
    for f in s['report_fsat']:
        lines += ['', f'Mix with satellite fraction {f:.2f} (minus centrals only):']
        for sim_type, sim, _ in entries:
            key = sim_key(sim_type, sim)
            d = s[f'{key}/diff_fsat{f:.2f}']
            lines.append(f'  {key:40s} max|diff| = {np.max(np.abs(d)):.3f}  '
                         f'max|diff|/sigma = {np.max(np.abs(d) / band):.2f}')
    if all(f'{sim_key(t, sim)}/ion_change' in s for t, sim, _ in entries):  # not in older npz
        lines += ['', 'Relative change against centrals only, (whole sample or mix) / centrals only - 1, '
                  '+- bootstrap error:',
                  'ion = <DSigma_ion>, tot = <DSigma_tot>, ratio = f_gas; (1) = at R = 1 arcmin; '
                  'max = the largest |change| (signed), at R [arcmin]']
        for tag, title in [('', 'Whole sample')] + [(f'_fsat{f:.2f}', f'Mix with satellite fraction {f:.2f}')
                                                     for f in s['report_fsat']]:
            lines += ['', f'{title}:',
                      f"{'simulation':40s} {'f_sat':>6s} {'ion(1)':>15s} {'max ion':>15s} {'at R':>6s} "
                      f"{'tot(1)':>15s} {'max tot':>15s} {'at R':>6s} {'max ratio':>15s} {'at R':>6s}"]
            for sim_type, sim, _ in entries:
                key = sim_key(sim_type, sim)
                f_sat = float(tag[5:]) if tag else float(s[f'{key}/fsat_natural'])
                cols = []
                for q in ('ion_change', 'tot_change', 'ratio_change'):
                    v, e = s[f'{key}/{q}{tag}'], s[f'{key}/err_{q}{tag}']
                    i = int(np.argmax(np.abs(v)))
                    if q != 'ratio_change':
                        cols.append(f'{f"{v[0]:+.3f} +- {e[0]:.3f}":>15s}')
                    cols += [f'{f"{v[i]:+.3f} +- {e[i]:.3f}":>15s}', f'{r[i]:6.3f}']
                lines.append(f'{key:40s} {f_sat:6.3f} ' + ' '.join(cols))
    if check is not None:
        lines += ['', f'Whole sample vs the unmasked column of {check}:']
        with np.load(check) as c:
            for sim_type, sim, _ in entries:
                key = sim_key(sim_type, sim)
                if f'{key}/unmasked_ratio' in c.files:
                    dev = np.max(np.abs(s[f'{key}/fgas_all'] / c[f'{key}/unmasked_ratio'] - 1))
                    lines.append(f"  {key:40s} max|ratio - 1| = {dev:.2e}  {'OK' if dev < 1e-8 else 'FAIL'}")
                else:
                    lines.append(f'  {key:40s} not in that file')
    Path(path).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main(path2config, from_npz=None, workers=1):
    """Stack (or reuse the cache), summarise and plot.

    Args:
        path2config (str): YAML configuration.
        from_npz (str, optional): Profiles file of an earlier run to redraw from.
        workers (int, optional): Stacking tasks in parallel. Defaults to 1.
    """
    with open(path2config) as f:
        config = yaml.safe_load(f)
    sc, pc = config['stack'], config['plot']
    params = dict(projection=sc.get('projection', 'yz'), pixel_size=float(sc.get('pixel_size', 0.2)),
                  min_radius=float(sc.get('min_radius', 1.0)), max_radius=float(sc.get('max_radius', 6.0)),
                  num_radii=int(sc.get('num_radii', 9)),
                  halo_abundance_target=float(sc['halo_abundance_target']),
                  halo_mass_upper=float(sc.get('halo_mass_upper', 5e14)))
    z_default = float(sc.get('redshift', 0.5))
    entries = [(suite['sim_type'], sim, float(sim.get('redshift', z_default)))
               for suite in config['simulations'] for sim in suite['sims']]
    now = datetime.now()
    fig_dir = Path(pc.get('fig_path', '../figures/')) / now.strftime('%Y-%m') / now.strftime('%m-%d')
    fig_dir.mkdir(parents=True, exist_ok=True)
    name = pc.get('fig_name', 'fgas_satellites')
    if from_npz:
        s = dict(np.load(from_npz))
    else:
        tasks = [dict(sim_type=t, sim=sim, z=z, p_type=pt, params=params, cache_dir=sc['cache_dir'])
                 for pt in ('ionized_gas', 'total') for t, sim, z in entries]
        with Pool(max(1, min(workers, len(tasks)))) as pool:
            done = pool.map(stack_task, tasks)
        paths = {(d['key'], d['p_type']): d['path'] for d in done}
        s = summarise(entries, paths, [float(f) for f in pc.get('report_fsat', [])],
                      int(pc.get('n_boot', 1000)), int(pc.get('seed', 1)))
        s['config'] = np.asarray(str(path2config))
        np.savez(fig_dir / f'{name}_profiles.npz', **s)
        print(f'Profiles: {fig_dir / (name + "_profiles.npz")}')
    band = load_band(pc['data_path'], s['radii'])
    write_summary(s, entries, band, fig_dir / f'{name}_summary.txt', path2config,
                  pc.get('check_against'))
    plot(s, entries, pc, band, fig_dir / f"{name}.{pc.get('fig_type', 'pdf')}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('-p', '--path2config', required=True)
    ap.add_argument('--from-npz', default=None)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    main(a.path2config, a.from_npz, a.workers)
