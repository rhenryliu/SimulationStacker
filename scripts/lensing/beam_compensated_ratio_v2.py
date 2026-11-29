"""beam_compensated_ratio_v2.py

Extends beam_compensated_ratio.py by overlaying additional gas-component
ratios (e.g. gas/total, baryon/total) alongside the primary ionized_gas/total
simulation profiles.

The extra ratios are specified in the master YAML under ``extra_sim_ratios``.
Each entry must have:
    numerator  : particle type string (e.g. 'gas', 'baryon')
    linestyle  : matplotlib linestyle (e.g. '--', ':')

All other stacking parameters (denominator particle type, pixel size, beam
size, filter type, radial range, etc.) are shared with the primary ratio and
come from ``no_beam_config``.  The denominator map is stacked only once per
simulation and reused for all ratios.

If ``extra_sim_ratios`` is absent from the master config this script behaves
identically to beam_compensated_ratio.py.

The beam-compensation logic (Phases 1–2) and the data overlay (Phase 4) are
unchanged from beam_compensated_ratio.py.

Caching: with ``compensation.load_beam_factor`` (default true) the per-sim beam
factors are read from the file plot_beam_factors.py writes (``beam_factor.npz_path``
in the beamTest config), and the beamTest sims are only stacked if that file is
missing or was made with different beamTest settings.  With
``compensation.save_compensated`` (default true) the beam-compensated data points
are written to ``../data/beam_compensated/``.

Usage
-----
    python lensing/beam_compensated_ratio_v2.py -p configs/lensing/beam_compensated_z05.yaml
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import yaml
import argparse
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u

sys.path.append('../src/')
from utils import arcmin_to_comoving, comoving_to_arcmin  # type: ignore
from stacker import SimulationStacker  # type: ignore
from snr import detection_snr
from halos import select_halos  # type: ignore
import figure_data  # type: ignore

sys.path.append('../../illustrisPython/')
import illustris_python as il  # type: ignore  # noqa: F401 (needed by stacker internals)

# ---------------------------------------------------------------------------
# Matplotlib style — matches compare_data_ratio.py exactly
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern", "CMU Serif", "DejaVu Serif", "Times New Roman"],
    "text.usetex": True,
    "mathtext.fontset": "cm",
    "font.size": 18,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 14,
})

_OMEGA_B_TNG_FALLBACK      = 0.0456
_OMEGA_B_SIMBA_FALLBACK    = 0.048
_OMEGA_B_FLAMINGO_FALLBACK = 0.0486  # header provides it; fallback should never trigger

# Fixed colours for the FLAMINGO feedback variants, keyed by feedback name.
# The 'hot' colormap previously used gave Jet_fgas-4sigma a pale yellow that is
# illegible in print. Keep in sync with compare_data_ratio.py / plot_beam_factors.py.
_FLAMINGO_COLOURS = {
    'L1_m9':           '#B30000',  # dark red (fiducial)
    'fgas-8sigma':     '#FF7F0E',  # orange
    'Jet_fgas-4sigma': '#C71585',  # magenta
}


def load_measurements_npz(path: str) -> dict:
    """Load a nested dict saved by the companion save_measurements_npz helper.

    The ``.npz`` file is expected to use keys of the form
    ``"outer_key/inner_key"``, which are reconstructed into a two-level dict.

    Args:
        path: Path to the ``.npz`` file.

    Returns:
        Nested ``{outer_key: {inner_key: np.ndarray}}`` mapping.
    """
    archive = np.load(path)
    out: dict = {}
    for k in archive.files:
        outer_key, inner_key = k.split("/", 1)
        out.setdefault(outer_key, {})[inner_key] = archive[k]
    return out


def _beam_factor_settings(bt_config: dict) -> str:
    """Canonical string of the beamTest settings that determine the beam factor.

    Stored in the beam-factor ``.npz`` and compared on load, so a file made with
    different stacking settings or simulations is restacked rather than used.
    The field-caching flags are dropped since they do not change the numbers.
    Keep in sync with plot_beam_factors.py.

    Args:
        bt_config: Parsed beamTest YAML config.

    Returns:
        JSON string of the ``stack`` and ``simulations`` sections, keys sorted.
    """
    stack = {k: v for k, v in bt_config['stack'].items()
             if k not in ('load_field', 'save_field')}
    return json.dumps({'stack': stack, 'simulations': bt_config['simulations']},
                      sort_keys=True)


def load_beam_factor_npz(path, bt_config: dict) -> Optional[dict]:
    """Load the per-sim beam factors written by plot_beam_factors.py.

    Keep in sync with plot_beam_factors.py.

    Args:
        path: Path to the beam-factor ``.npz``.
        bt_config: Parsed beamTest config the file should correspond to.

    Returns:
        Dict with ``theta_arcmin`` (n_radii,), ``sim_labels`` (n_sims,),
        ``beam_factor`` and ``beam_factor_err`` (n_sims, n_radii), or None
        (with the reason printed) if the file is missing or was made with
        different beamTest settings.
    """
    path = Path(path)
    if not path.exists():
        print(f"No beam factor file at {path}; stacking the beamTest simulations.")
        return None
    with np.load(path, allow_pickle=False) as archive:
        if str(archive['settings']) != _beam_factor_settings(bt_config):
            print(f"[warn] Beam factor file {path} was made with different beamTest "
                  "settings; stacking the beamTest simulations instead.")
            return None
        out = {k: archive[k] for k in
               ('theta_arcmin', 'sim_labels', 'beam_factor', 'beam_factor_err')}
    print(f"Loaded beam factor from {path}")
    return out


def save_compensated_npz(path, data: dict) -> None:
    """Write the beam-compensated data points to an ``.npz``, atomically.

    Writes to a temporary file in the same directory and renames it into place,
    so a failed run never leaves a truncated file behind.

    Args:
        path: Destination ``.npz`` path.
        data: Arrays to save.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The suffix must stay '.npz': np.savez appends '.npz' to any other name.
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, **data)
    os.replace(tmp, path)


def _resolve_stacker(sim_type_name: str, sim: dict, redshift: float,
                     verbose: bool) -> tuple:
    """Instantiate a SimulationStacker and resolve Omega_b.

    Args:
        sim_type_name: ``'IllustrisTNG'`` or ``'SIMBA'``.
        sim: Single simulation entry from the YAML ``sims`` list.
        redshift: Snapshot redshift.
        verbose: Whether to print warnings.

    Returns:
        ``(stacker, sim_label, omega_b)``
    """
    # Per-sim redshift override: a sim entry may declare its own 'redshift'
    # (e.g. a FLAMINGO z=0.30 snapshot substituted into a z=0.26 comparison);
    # otherwise fall back to the config-level redshift passed in.
    z = sim.get('redshift', redshift)

    if sim_type_name == 'IllustrisTNG':
        stacker   = SimulationStacker(sim['name'], sim['snapshot'],
                                      z=z, simType=sim_type_name,
                                      ea_correction=sim.get('ea_correction', False))
        sim_label = sim['name']
        try:
            omega_b = stacker.header['OmegaBaryon']
        except KeyError:
            omega_b = _OMEGA_B_TNG_FALLBACK
            if verbose:
                print(f"  [warn] OmegaBaryon missing in {sim_label} header; "
                      f"using fallback {_OMEGA_B_TNG_FALLBACK}")

    elif sim_type_name == 'SIMBA':
        stacker   = SimulationStacker(sim['name'], sim['snapshot'],
                                      z=z, simType=sim_type_name,
                                      feedback=sim['feedback'],
                                      ea_correction=sim.get('ea_correction', False))
        # sim_label = f"{sim['name']}_{sim['feedback']}"
        sim_label = f"SIMBA-100"
        try:
            omega_b = stacker.header['OmegaBaryon']
        except KeyError:
            omega_b = _OMEGA_B_SIMBA_FALLBACK
            if verbose:
                print(f"  [warn] OmegaBaryon missing in {sim_label} header; "
                      f"using fallback {_OMEGA_B_SIMBA_FALLBACK}")

    elif sim_type_name == 'FLAMINGO':
        stacker   = SimulationStacker(sim['name'], sim['snapshot'],
                                      z=z, simType=sim_type_name,
                                      feedback=sim['feedback'],
                                      ea_correction=sim.get('ea_correction', False))
        # '-' instead of '_' so labels render under usetex
        sim_label = f"FLAMINGO {sim['feedback']}".replace('_', '-')
        try:
            omega_b = stacker.header['OmegaBaryon']
        except KeyError:
            omega_b = _OMEGA_B_FLAMINGO_FALLBACK
            if verbose:
                print(f"  [warn] OmegaBaryon missing in {sim_label} header; "
                      f"using fallback {_OMEGA_B_FLAMINGO_FALLBACK}")

    else:
        raise ValueError(f"Unknown simulation type: {sim_type_name!r}. "
                         "Expected 'IllustrisTNG', 'SIMBA' or 'FLAMINGO'.")

    return stacker, sim_label, omega_b


def sham_parent_halo_stats(stacker: SimulationStacker,
                           halo_abundance_target: Optional[float],
                           halo_mass_upper: float = 5e14) -> tuple:
    """Mean parent-halo mass (Msun/h) and R200m (comoving kpc/h) of the SHAM sample.

    Replicates the subhalo selection performed inside
    ``SimulationStacker.stack_on_array`` (the ``use_subhalos=True`` branch):
    subhalos are abundance-matched by stellar mass within a parent-mass
    pre-filter, then the GroupMass and GroupRad of their parent FoF groups are
    averaged.  ``halo_mass_upper`` defaults to the ``stackMap`` default (5e14)
    since the data configs do not set it.

    Args:
        stacker: Instantiated SimulationStacker.
        halo_abundance_target: Target number density in (cMpc/h)^-3.  If None,
            falls back to the stack_on_array default of 5e-4.
        halo_mass_upper: Upper parent-mass bound (Msun/h) for the pre-filter.

    Returns:
        Tuple ``(mean_mass, mean_R200m)`` with the mean parent-halo mass in
        Msun/h and the mean parent-halo R200m in comoving kpc/h.
    """
    if halo_abundance_target is None:
        halo_abundance_target = 5e-4
    subhalos    = stacker.loadSubHalos()
    parents     = stacker.loadHalos()
    parent_mass = parents['GroupMass'][subhalos['SubhaloGrNr']]
    valid       = np.where(parent_mass <= halo_mass_upper)[0]
    local_mask  = select_halos(subhalos['SubhaloMStar'][valid], 'abundance',
                               target_number=halo_abundance_target,
                               Lbox=stacker.header['BoxSize'])
    halo_mask   = valid[local_mask]
    parent_grnr = subhalos['SubhaloGrNr'][halo_mask]
    mean_mass   = np.mean(parents['GroupMass'][parent_grnr])   # Msun/h
    mean_R200m  = np.mean(parents['GroupRad'][parent_grnr])    # comoving kpc/h
    return mean_mass, mean_R200m


def main(path2config: str, verbose: bool = True) -> None:
    """Run the beam-compensated gas fraction comparison and save the figure.

    Args:
        path2config: Path to the master YAML configuration file.
        verbose: If True, print progress messages to stdout.
    """
    config_dir = Path(path2config).parent

    with open(path2config) as f:
        master = yaml.safe_load(f)

    with open(config_dir / master['beam_test_config']) as f:
        bt_config = yaml.safe_load(f)

    with open(config_dir / master['no_beam_config']) as f:
        nb_config = yaml.safe_load(f)

    comp_config      = master.get('compensation', {})
    plot_config      = master.get('plot', {})
    extra_sim_ratios = master.get('extra_sim_ratios', [])

    use_sim_scatter  = comp_config.get('use_sim_scatter', False)
    load_beam_factor = comp_config.get('load_beam_factor', True)
    save_compensated = comp_config.get('save_compensated', True)

    # ---- Output path: figures/<year-month>/<month-day>/ ----
    now      = datetime.now()
    fig_path = (
        Path(plot_config.get('fig_path', '../figures/'))
        / now.strftime("%Y-%m")
        / now.strftime("%m-%d")
    )
    fig_path.mkdir(parents=True, exist_ok=True)

    fig_name        = plot_config.get('fig_name', 'beam_compensated_ratio')
    fig_type        = plot_config.get('fig_type', 'pdf')
    plot_error_bars = plot_config.get('plot_error_bars', True)
    do_plot_r200m   = plot_config.get('plot_r200m', True)

    fig, ax = plt.subplots(figsize=(10, 8))
    cosmo_ref: Optional[FlatLambdaCDM] = None

    # R200m reference line: cached from the first IllustrisTNG noBeam sim.
    R200m_arcmin_ref: Optional[float] = None
    R200m_label: Optional[str] = None

    t0 = time.time()

    # ==========================================================================
    # Phase 1: compute beam compensation factor from beamTest simulations
    # ==========================================================================
    bt_stack = bt_config['stack']

    bt_redshift     = bt_stack.get('redshift',        0.5)
    bt_rad_distance = bt_stack.get('rad_distance',    1.0)
    bt_pType        = bt_stack.get('particle_type',   'ionized_gas')
    bt_filter_type  = bt_stack.get('filter_type',     'DSigma')
    bt_pixel_size   = bt_stack.get('pixel_size',      0.5)
    bt_beam_size    = bt_stack.get('beam_size',        1.6)
    bt_stamp_res    = bt_stack.get('stamp_res',        None)   # ThumbStack-like stamps, numerator only
    bt_pType2       = bt_stack.get('particle_type_2', 'ionized_gas')
    bt_filter_type2 = bt_stack.get('filter_type_2',   'DSigma')
    bt_pixel_size_2 = bt_stack.get('pixel_size_2',    0.2)
    bt_beam_size_2  = bt_stack.get('beam_size_2',     None)

    bt_base_kwargs = dict(
        minRadius    = bt_stack.get('min_radius',   1.0),
        maxRadius    = bt_stack.get('max_radius',   6.0),
        numRadii     = bt_stack.get('num_radii',    9),
        projection   = bt_stack.get('projection',   'yz'),
        save         = bt_stack.get('save_field',   True),
        load         = bt_stack.get('load_field',   True),
        radDistance  = bt_rad_distance,
        mask         = bt_stack.get('mask_haloes',  False),
        maskRad      = bt_stack.get('mask_radii',   3.0),
        use_subhalos = bt_stack.get('use_subhalos', False),
        halo_abundance_target = bt_stack.get('halo_abundance_target', None),
    )

    # The cached file (written by plot_beam_factors.py) holds the same per-sim
    # ratios as the loop below; stack instead if it is missing or stale.
    bf_path = bt_config.get('beam_factor', {}).get(
        'npz_path', f'../data/beam_factors/beam_factor_z{bt_redshift}.npz')
    cached = load_beam_factor_npz(bf_path, bt_config) if load_beam_factor else None

    beam_factors: list = []   # one (n_radii,) array per simulation

    if cached is not None:
        beam_factors    = list(cached['beam_factor'])
        bt_theta_arcmin = cached['theta_arcmin']
    else:
        bt_radii = None

        for sim_group in bt_config['simulations']:
            sim_type_name = sim_group['sim_type']
            for sim in sim_group['sims']:
                stacker, sim_label, _ = _resolve_stacker(
                    sim_type_name, sim, bt_redshift, verbose)

                if verbose:
                    print(f"[beamTest] Processing {sim_label}")

                radii_b, profiles_b = stacker.stackMap(
                    bt_pType,  filterType=bt_filter_type,
                    pixelSize=bt_pixel_size, beamSize=bt_beam_size, stampRes=bt_stamp_res,
                    **bt_base_kwargs)
                radii_n, profiles_n = stacker.stackMap(
                    bt_pType2, filterType=bt_filter_type2,
                    pixelSize=bt_pixel_size_2, beamSize=bt_beam_size_2,
                    **bt_base_kwargs)

                # Ratio of halo-means for this simulation.  No baryon normalisation
                # since pType == pType2 (same particle, different resolution/beam).
                mean_b = np.mean(profiles_b, axis=1)   # (n_radii,)
                mean_n = np.mean(profiles_n, axis=1)
                beam_factors.append(mean_b / mean_n)

                if bt_radii is None:
                    bt_radii = radii_b

        # bt_radii * bt_rad_distance gives the x-axis in arcmin, matching the data.
        bt_theta_arcmin = bt_radii * bt_rad_distance

    # Mean across simulations — each sim contributes equally regardless of
    # halo count, so we average the per-sim ratios rather than pooling halos.
    beam_factor_arr     = np.array(beam_factors)                      # (n_sims, n_radii)
    beam_factor         = np.mean(beam_factor_arr, axis=0)            # (n_radii,)
    beam_factor_scatter = np.std(beam_factor_arr, axis=0, ddof=1)     # (n_radii,)

    if verbose:
        print(f"Beam factor (mean over {len(beam_factors)} sims): {beam_factor}")

    # ==========================================================================
    # Phase 2: compensate the data
    # ==========================================================================
    data       = load_measurements_npz(plot_config['data_path'])
    key        = 'source_bin_0'
    theta_data = data[key]['ksz_theta_arcmin']
    ratio_data = data[key]['ratio']
    sigma_data = data[key]['ratio_err']
    cov_data   = data[key]['ratio_cov_h']

    # Sanity check: beamTest radii should match the data theta grid (both 9-point,
    # 1–6 arcmin, equally spaced).
    if not np.allclose(bt_theta_arcmin, theta_data, rtol=1e-3):
        print("[warn] beamTest radii do not match data theta grid — "
              "the beam correction will be approximate.")
        print(f"  beamTest theta: {bt_theta_arcmin}")
        print(f"  data theta    : {theta_data}")

    R_compensated = ratio_data / beam_factor

    # Propagate covariance: D @ cov_data @ D^T where D = diag(1/beam_factor).
    inv_bf = 1.0 / beam_factor
    cov_compensated = np.outer(inv_bf, inv_bf) * cov_data

    sigma_comp_sq = (sigma_data * inv_bf) ** 2
    if use_sim_scatter:
        # Full (n_radii, n_radii) beam factor covariance across simulations.
        cov_beam    = np.cov(beam_factor_arr, rowvar=False)   # (n_radii, n_radii)
        jac         = ratio_data / beam_factor ** 2            # d(R_comp)/d(bf)
        cov_scatter = np.outer(jac, jac) * cov_beam
        cov_compensated += cov_scatter
        sigma_comp_sq   += np.diag(cov_scatter)
    sigma_compensated = np.sqrt(sigma_comp_sq)

    # ==========================================================================
    # Phase 3: noBeam simulation profiles
    # ==========================================================================
    nb_stack = nb_config['stack']

    nb_redshift     = nb_stack.get('redshift',        0.5)
    nb_rad_distance = nb_stack.get('rad_distance',    1.0)
    nb_pType        = nb_stack.get('particle_type',   'ionized_gas')
    nb_filter_type  = nb_stack.get('filter_type',     'DSigma')
    nb_pixel_size   = nb_stack.get('pixel_size',      0.2)
    nb_beam_size    = nb_stack.get('beam_size',       None)
    nb_pType2       = nb_stack.get('particle_type_2', 'total')
    nb_filter_type2 = nb_stack.get('filter_type_2',   'DSigma')
    nb_pixel_size_2 = nb_stack.get('pixel_size_2',    0.2)
    nb_beam_size_2  = nb_stack.get('beam_size_2',     None)
    # Exported-data column for the plotted fraction, e.g. 'fgas' or 'fbaryon'.
    y_name = {'ionized_gas': 'fgas', 'baryon': 'fbaryon'}.get(nb_pType, f'f_{nb_pType}')

    nb_base_kwargs = dict(
        minRadius    = nb_stack.get('min_radius',   1.0),
        maxRadius    = nb_stack.get('max_radius',   6.0),
        numRadii     = nb_stack.get('num_radii',    9),
        projection   = nb_stack.get('projection',   'yz'),
        save         = nb_stack.get('save_field',   True),
        load         = nb_stack.get('load_field',   True),
        radDistance  = nb_rad_distance,
        mask         = nb_stack.get('mask_haloes',  False),
        maskRad      = nb_stack.get('mask_radii',   3.0),
        use_subhalos = nb_stack.get('use_subhalos', False),
        halo_abundance_target = nb_stack.get('halo_abundance_target', None),
    )

    # Pre-build sim_label → colour mapping from the noBeam config, using the
    # same colourmap logic as compare_data_ratio.py so colours are identical
    # for the same simulations.
    colour_for_sim: dict = {}
    for i, sim_group in enumerate(nb_config['simulations']):
        cmap    = matplotlib.colormaps[['plasma', 'twilight', 'hot'][i]]  # type: ignore[attr-defined]
        n_sims  = len(sim_group['sims'])
        colours = cmap(np.linspace(0.2, 0.85, n_sims))
        for j, sim in enumerate(sim_group['sims']):
            if sim_group['sim_type'] == 'IllustrisTNG':
                label  = sim['name']
                colour = colours[j]
            elif sim_group['sim_type'] == 'FLAMINGO':
                label  = f"FLAMINGO {sim['feedback']}".replace('_', '-')
                colour = _FLAMINGO_COLOURS.get(sim['feedback'], colours[j])
            else:
                label  = f"{sim['name']}_{sim['feedback']}"
                label  = f"SIMBA-100"
                colour = colours[j]
            colour_for_sim[label] = colour

    for sim_group in nb_config['simulations']:
        sim_type_name = sim_group['sim_type']
        for sim in sim_group['sims']:
            stacker, sim_label, omega_b = _resolve_stacker(
                sim_type_name, sim, nb_redshift, verbose)

            cosmo = FlatLambdaCDM(
                H0=100 * stacker.header['HubbleParam'],
                Om0=stacker.header['Omega0'],
                Tcmb0=2.7255 * u.K,
                Ob0=omega_b,
            )
            if cosmo_ref is None:
                cosmo_ref = cosmo

            # Mean parent-halo mass and R200m of the SHAM-selected sample.
            mean_mass, R200m_kpch = sham_parent_halo_stats(
                stacker, nb_stack.get('halo_abundance_target', None))
            if verbose:
                print(f"  {sim_label}: mean M = {mean_mass:.3e} Msun/h "
                      f"(log10 = {np.log10(mean_mass):.3f}), "
                      f"mean R200m = {R200m_kpch:.3f} comoving kpc/h")

            # Cache R200m (arcmin) from the first IllustrisTNG sim for the vline.
            if (do_plot_r200m and sim_type_name == 'IllustrisTNG'
                    and R200m_arcmin_ref is None):
                R200m_arcmin_ref = comoving_to_arcmin(R200m_kpch, nb_redshift, cosmo=cosmo)
                R200m_label = sim_label

            if verbose:
                print(f"[noBeam] Processing {sim_label}")

            f_baryon = omega_b / stacker.header['Omega0']
            factor   = 1.0 / f_baryon
            colour   = colour_for_sim[sim_label]
            x_axis   = None   # set on first stack

            # Stack the shared denominator once and reuse for all ratios.
            radii1, profiles1 = stacker.stackMap(
                nb_pType2, filterType=nb_filter_type2,
                pixelSize=nb_pixel_size_2, beamSize=nb_beam_size_2,
                **nb_base_kwargs)
            mean1 = np.mean(profiles1, axis=1)
            err1  = np.std(profiles1, axis=1) / np.sqrt(profiles1.shape[1])

            # ---- primary ratio (ionized_gas / total, solid line + marker) ----
            radii0, profiles0 = stacker.stackMap(
                nb_pType, filterType=nb_filter_type,
                pixelSize=nb_pixel_size, beamSize=nb_beam_size,
                **nb_base_kwargs)
            x_axis = radii0 * nb_rad_distance
            mean0  = np.mean(profiles0, axis=1)

            profiles_plot = mean0 / mean1 * factor
            ax.plot(x_axis, profiles_plot,
                    label=sim_label, color=colour, lw=2, marker='o', ls='-')

            if plot_error_bars:
                err0         = np.std(profiles0, axis=1) / np.sqrt(profiles0.shape[1])
                profiles_err = np.abs(profiles_plot) * np.sqrt(
                    (err0 / mean0)**2 + (err1 / mean1)**2)
                ax.fill_between(x_axis,
                                profiles_plot - profiles_err,
                                profiles_plot + profiles_err,
                                color=colour, alpha=0.2)
            figure_data.record('', sim_label, theta_arcmin=x_axis, **{
                y_name: profiles_plot,
                f'{y_name}_err': profiles_err if plot_error_bars else None})

            # ---- extra ratios (gas/total, baryon/total, …) ----
            for extra in extra_sim_ratios:
                extra_pType = extra['numerator']
                extra_ls    = extra['linestyle']

                if verbose:
                    print(f"  [{sim_label}] extra ratio: {extra_pType}/{nb_pType2}")

                radii_e, profiles_e = stacker.stackMap(
                    extra_pType, filterType=nb_filter_type,
                    pixelSize=nb_pixel_size, beamSize=nb_beam_size,
                    **nb_base_kwargs)
                mean_e = np.mean(profiles_e, axis=1)

                profiles_extra = mean_e / mean1 * factor
                ax.plot(radii_e * nb_rad_distance, profiles_extra,
                        label='_nolegend_', color=colour, lw=2, ls=extra_ls, alpha=0.7)
                figure_data.record('', f'{sim_label} ({extra_pType}/{nb_pType2})',
                                   theta_arcmin=radii_e * nb_rad_distance,
                                   **{y_name: profiles_extra})

                # if plot_error_bars:
                if False:
                    err_e         = np.std(profiles_e, axis=1) / np.sqrt(profiles_e.shape[1])
                    profiles_extra_err = np.abs(profiles_extra) * np.sqrt(
                        (err_e / mean_e)**2 + (err1 / mean1)**2)
                    ax.fill_between(radii_e * nb_rad_distance,
                                    profiles_extra - profiles_extra_err,
                                    profiles_extra + profiles_extra_err,
                                    color=colour, alpha=0.2)

    # ==========================================================================
    # Phase 4: overlay beam-compensated data
    # ==========================================================================
    ax.errorbar(
        theta_data,
        R_compensated,
        yerr=sigma_compensated,
        fmt='s',
        color='black',
        label=r'DESI $\times$ ACT $\times$ HSC (beam-corrected)',
        markersize=6,
        capsize=2,
    )
    figure_data.record('', figure_data.plain(r'DESI $\times$ ACT $\times$ HSC (beam-corrected)'),
                       theta_arcmin=theta_data,
                       **{y_name: R_compensated, f'{y_name}_err': sigma_compensated})

    # ==========================================================================
    # Phase 5: Print out the SNR of the beam-compensated data detection
    # ==========================================================================
    snr_feedback = detection_snr(R_compensated, cov_compensated, null=1.0)
    print(f"Beam-compensated data detection SNR (relative to null=1): {snr_feedback:.2f}")

    if save_compensated:
        comp_path = (Path('../data/beam_compensated')
                     / f'beam_compensated_{nb_pType}_{nb_pType2}_z{nb_redshift}.npz')
        save_compensated_npz(comp_path, dict(
            theta_arcmin      = theta_data,
            ratio             = ratio_data,
            ratio_err         = sigma_data,
            ratio_cov         = cov_data,
            beam_factor       = beam_factor,
            R_compensated     = R_compensated,
            sigma_compensated = sigma_compensated,
            cov_compensated   = cov_compensated,
            snr               = snr_feedback,
            use_sim_scatter   = use_sim_scatter,
            data_path         = str(plot_config['data_path']),
        ))
        print(f'Saved beam-compensated data points to {comp_path}')

    # ==========================================================================
    # Figure cosmetics
    # ==========================================================================
    if cosmo_ref is not None:
        secax_x = ax.secondary_xaxis(
            'top',
            functions=(
                lambda arcmin: arcmin_to_comoving(arcmin, nb_redshift, cosmo_ref) / 1e3,
                lambda mpc_h:  comoving_to_arcmin(mpc_h * 1e3, nb_redshift, cosmo_ref),
            ),
        )
        secax_x.set_xlabel(r'R [comoving Mpc/h]')

    ax.axhline(1.0, color='k', ls='--', lw=1.5, label='_nolegend_')

    # Vertical dotted line at mean R200m of the first IllustrisTNG sim's halos.
    if do_plot_r200m and R200m_arcmin_ref is not None:
        ax.axvline(R200m_arcmin_ref, color='gray', ls=':', lw=2,
                   label=rf'$\langle R_{{200\mathrm{{m}}}} \rangle$ ({R200m_label})')

    ax.set_xlabel(r'$\theta$ [arcmin]')
    # ax.set_ylabel(
    #     r'$\frac{\langle \Delta \Sigma_{\rm kSZ} \rangle}'
    #     r'{\langle \Delta \Sigma_{\rm lens} \rangle} \times \frac{\Omega_m}{\Omega_b}$'
    # )
    ax.set_ylabel(plot_config.get('ylabel', r'$f_{\rm gas}(R)$'))
    ax.set_xlim(0.0, nb_stack.get('max_radius', 6.0) * nb_rad_distance + 0.5)
    ax.grid(True, alpha=0.3)

    # Two-part legend:
    #   1. Sim colours + data (from the labeled artists above)
    #   2. Ratio-type key showing what each linestyle means
    leg1 = ax.legend(loc='best')
    ax.add_artist(leg1)

    if extra_sim_ratios:
        ratio_handles = [
            Line2D([0], [0], color='gray', lw=2, ls='-', marker='o',
                   label=nb_pType.replace('_', ' '))
        ]
        for extra in extra_sim_ratios:
            ratio_handles.append(
                Line2D([0], [0], color='gray', lw=2, ls=extra['linestyle'],
                       label=extra['numerator'])
            )
        ax.legend(handles=ratio_handles, loc='lower left', title='Gas component',
                  title_fontsize=13)

    fig.tight_layout()

    out_stem = f'beam_compensated_{nb_pType}_{nb_pType2}_{fig_name}_z{nb_redshift}'
    out_path = fig_path / f'{out_stem}.{fig_type}'
    print(f'Saving figure to {out_path}')
    fig.savefig(out_path, dpi=150)  # type: ignore
    figure_data.save(out_path)
    plt.close(fig)

    print(f'Done. Elapsed: {time.time() - t0:.1f} s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Plot beam-compensated gas fraction ratio with extra gas-component overlays.',
    )
    parser.add_argument(
        '-p', '--path2config',
        type=str,
        default='./configs/lensing/beam_compensated_z05.yaml',
        help='Path to the master YAML configuration file.',
    )
    args = vars(parser.parse_args())
    print(f"Config: {args['path2config']}")
    main(**args)
