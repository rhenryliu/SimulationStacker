import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import h5py

# from scipy.stats import binned_statistic_2d
# from scipy.ndimage import gaussian_filter
from matplotlib.colors import LogNorm
from matplotlib.colors import SymLogNorm
import matplotlib
import matplotlib.cm as cm

# from abacusnbody.analysis.tsc import tsc_parallel
import time

from astropy.cosmology import FlatLambdaCDM
import astropy.units as u

# Import packages

sys.path.append('../src/')
# from filter_utils import *
# from SZstacker import SZMapStacker # type: ignore
from stacker import SimulationStacker
from utils import arcmin_to_comoving, comoving_to_arcmin, flamingo_label
from halos import select_massive_halos
# Sibling module in this directory (Python puts the running script's own
# directory on sys.path); must come after the '../src/' append above.
from halo_stats import fit_label, host_radius_arcmin, load_fitted_abundances, require_masked_map

sys.path.append('../../illustrisPython/')
import illustris_python as il # type: ignore

import yaml
import argparse
from pathlib import Path
from datetime import datetime


# --- NEW: set default font to Computer Modern (with fallbacks) and increase tick fontsize ---
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern", "CMU Serif", "DejaVu Serif", "Times New Roman"],
    "text.usetex": True,
    "mathtext.fontset": "cm",
    # Base font sizes (adjust as desired)
    "font.size": 20,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 20,
})
# --- END NEW ---

# Fixed colours for the FLAMINGO feedback variants, keyed by feedback name.
# Kept in sync with compare_data_ratio.py / beam_compensated_ratio_v2.py so the
# same simulation is the same colour across every figure in the paper.
_FLAMINGO_COLOURS = {
    'L1_m9':           '#B30000',  # dark red (fiducial)
    'fgas-8sigma':     '#FF7F0E',  # orange
    'Jet_fgas-4sigma': '#C71585',  # magenta
    'Mstar-1sigma':             '#17BECF',  # cyan
    'Mstar-1sigma_fgas-4sigma': '#2E8B57',  # sea green
}

# # Set matplotlib to use Computer Modern font
# plt.rcParams['font.family'] = 'serif'
# plt.rcParams['font.serif'] = ['Computer Modern Roman']
# plt.rcParams['text.usetex'] = True
# plt.rcParams['mathtext.fontset'] = 'cm'

def main(path2config, from_npz=None, unmasked_only=False, verbose=True):
    """Main function to process the simulation maps.

    Args:
        path2config (str): Path to the configuration file.
        from_npz (str, optional): Profiles file of an earlier run
            (``..._profiles.npz``); if given, the profiles are read from it
            instead of being stacked. The guide-line radius of each row is read
            from it too if saved there (since 2026-10-07), otherwise
            recomputed from the halo catalogues. Defaults to None.
        unmasked_only (bool, optional): If True, stack and draw only the
            unmasked column (no masked map is read), and write
            ``..._unmasked.<fig_type>`` and ``..._unmasked_profiles.npz``
            instead of the full figure's files. A quick look at a new halo
            selection before its masked maps exist. Defaults to False.
        verbose (bool, optional): If True, prints detailed information. Defaults to True.

    Raises:
        ValueError: If the configuration file is invalid or missing required fields.
    """

    with open(path2config) as f:
        config = yaml.safe_load(f)
    
    stack_config = config.get('stack', {})
    plot_config = config.get('plot', {})

    # Stacking parameters
    redshift = stack_config.get('redshift', 0.5)
    filterType = stack_config.get('filter_type', 'CAP')
    loadField = stack_config.get('load_field', True)
    saveField = stack_config.get('save_field', True)
    radDistance = stack_config.get('rad_distance', 1.0)
    pType = stack_config.get('particle_type', 'tau')
    projection = stack_config.get('projection', 'xy')
    # Radial grid. Defaults reproduce the values previously hardcoded below, so
    # configs without these keys are unaffected. The 'ringring' filter needs
    # min_radius > CAP_ringring's r0 (1.0 arcmin): at min_radius == r0 the inner
    # annulus is empty and the filter silently returns 0.
    minRadius = stack_config.get('min_radius', 1.0)
    maxRadius = stack_config.get('max_radius', 6.0)
    nRadii = stack_config.get('num_radii', 11)

    # Halo selection. The defaults are stackMap's own (mass cut), so configs
    # without these keys keep their sample; use_subhalos: true selects SHAM.
    selection_kwargs = dict(
        use_subhalos=stack_config.get('use_subhalos', False),
        halo_abundance_target=stack_config.get('halo_abundance_target', 5e-4),
        halo_mass_avg=stack_config.get('halo_mass_avg', 10 ** (13.22)),
        halo_mass_upper=stack_config.get('halo_mass_upper', 5 * 10 ** (14)),
    )
    # Optional per-simulation SHAM densities fitted on lensing
    # (lensing/fit_dsigma_ksz.py); each replaces halo_abundance_target.
    fit_path = stack_config.get('abundance_from_fit')
    fitted_abundances = None
    if fit_path is not None:
        if not selection_kwargs['use_subhalos']:
            raise ValueError("abundance_from_fit sets the SHAM density, so it needs use_subhalos: true")
        fitted_abundances = load_fitted_abundances(fit_path)

    # maskHaloes and maskRadii will be set in the loop
    pixelSize = stack_config.get('pixel_size', 0.5) # in arcmin

    # Plotting parameters
    # get the datetime for file naming
    now = datetime.now()
    yr_string = now.strftime("%Y-%m")
    dt_string = now.strftime("%m-%d")

    figPath = Path(plot_config.get('fig_path')) / yr_string / dt_string
    figPath.mkdir(parents=True, exist_ok=True)
    plotErrorBars = plot_config.get('plot_error_bars', True)
    figName = plot_config.get('fig_name', 'default_figure')
    figType = plot_config.get('fig_type', 'pdf')
    # Layout options; the defaults reproduce the original figure.
    showSuptitle = plot_config.get('suptitle', True)
    rowHeight = plot_config.get('row_height', 4.5)  # inches per row

    # Colour map per suite, keyed by name so that suites sharing a row keep
    # their own colours. Same maps as the old per-row choice for configs that
    # list SIMBA, IllustrisTNG, FLAMINGO in that order.
    suite_colourmaps = {'SIMBA': 'hsv', 'IllustrisTNG': 'twilight', 'FLAMINGO': 'plasma'}

    # One row per simulation suite in the config, in config order, four mask
    # columns. Deriving nRows from the config (rather than hardcoding it) keeps
    # the script working when a suite is commented out of the YAML. A suite
    # may set 'row' to share a row with another suite.
    suite_rows = [sim_type.get('row', k) for k, sim_type in enumerate(config['simulations'])]
    nRows = max(suite_rows) + 1
    if sorted(set(suite_rows)) != list(range(nRows)):
        raise ValueError(f"Suite rows must cover 0..{nRows - 1} without gaps: {suite_rows}")
    # Row labels: from the config if given, else the suite names in each row.
    row_labels = plot_config.get('row_labels') or [
        ' + '.join(st['sim_type'] for st, r in zip(config['simulations'], suite_rows) if r == row)
        for row in range(nRows)]
    # Define mask configurations: [maskRadii=1, 2, 3, False]
    mask_configs = [
        {'maskHaloes': True, 'maskRadii': 1.0},
        {'maskHaloes': True, 'maskRadii': 2.0},
        {'maskHaloes': True, 'maskRadii': 3.0},
        {'maskHaloes': False, 'maskRadii': None}
    ]
    if unmasked_only:
        mask_configs = [mc for mc in mask_configs if not mc['maskHaloes']]
    nCols = len(mask_configs)
    # 4.5 in per column (18 in for the full figure), but at least 7 in so a
    # one-column figure keeps room for its labels; the left margin for the
    # row labels keeps its absolute width.
    figWidth = max(4.5 * nCols, 7.0)
    marginScale = 18 / figWidth
    fig, axes = plt.subplots(nRows, nCols, figsize=(figWidth, rowHeight * nRows), sharex=True, sharey=True)
    axes = np.asarray(axes).reshape(nRows, nCols)

    # Output files; the unmasked-only quick look never replaces a full run's.
    outStem = f'{pType}_{figName}_z{redshift}' + ('_unmasked' if unmasked_only else '')

    t0 = time.time()
    # Stacked profiles, written next to the figure so the numbers quoted in the
    # text can be read back without restacking.
    profiles_out = {}
    # Guide lines: n x the mean R200m of the stacked hosts of each row's first
    # simulation, in arcmin (that simulation's own cosmology).
    row_rad_arcmin = {}
    stack_cache = {}  # FLAMINGO stacks, keyed by (feedback, snapshot, column)
    # Profiles of an earlier run, if redrawing instead of stacking. The keys
    # name only the simulation, so insist on the file this config writes.
    npz_in = None
    if from_npz:
        expected = f'{outStem}_profiles.npz'
        if Path(from_npz).name != expected:
            raise ValueError(f"--from-npz {from_npz!r} is not this config's profiles file ({expected!r})")
        npz_in = dict(np.load(from_npz))
        print(f"Redrawing from {from_npz} (no stacking)")
    
    # Loop over mask configurations (columns)
    for col_idx, mask_config in enumerate(mask_configs):
        maskHaloes = mask_config['maskHaloes']
        maskRadii = mask_config['maskRadii']
        
        if verbose:
            if maskHaloes:
                print(f"\n=== Processing column {col_idx + 1}: Masked with radius {maskRadii} ===")
            else:
                print(f"\n=== Processing column {col_idx + 1}: No masking ===")
        
        # Loop over simulation suites (each drawn in its row)
        for suite_idx, sim_type in enumerate(config['simulations']):
            sim_type_name = sim_type['sim_type']
            row_idx = suite_rows[suite_idx]
            ax = axes[row_idx, col_idx]
            
            colourmap = matplotlib.colormaps[suite_colourmaps.get(sim_type_name, 'plasma')] # type: ignore
            
            if sim_type_name == 'IllustrisTNG':
                TNG_sims = sim_type['sims']
                colours = colourmap(np.linspace(0.2, 0.85, len(TNG_sims)))
            elif sim_type_name == 'SIMBA':
                SIMBA_sims = sim_type['sims']
                if len(SIMBA_sims) > 1:
                    colours = colourmap(np.linspace(0.2, 0.85, len(SIMBA_sims)))
                else:
                    colours = colourmap(np.linspace(0.2, 0.85, 6))[-1:] # Use the last color if only one SIMBA sim, otherwise generate a range of colors
            elif sim_type_name == 'FLAMINGO':
                FLAMINGO_sims = sim_type['sims']
                fallback = colourmap(np.linspace(0.2, 0.85, len(FLAMINGO_sims)))
                colours = [_FLAMINGO_COLOURS.get(s['feedback'], fallback[k])
                           for k, s in enumerate(FLAMINGO_sims)]
            else:
                raise ValueError(f"Unknown simulation type: {sim_type_name}")

            if verbose:
                print(f"Processing simulations of type: {sim_type_name}")
            
            for j, sim in enumerate(sim_type['sims']):
                sim_name = sim['name']
                snapshot = sim['snapshot']
                
                if verbose:
                    print(f"Processing simulation: {sim_name}")

                sim_selection = dict(selection_kwargs)
                if fitted_abundances is not None:
                    label = fit_label(sim_type_name, sim)
                    if label not in fitted_abundances:
                        raise KeyError(f"No lensing fit for {label!r} in {fit_path}; "
                                       f"fitted: {sorted(fitted_abundances)}")
                    sim_selection['halo_abundance_target'] = fitted_abundances[label]
                    if verbose:
                        print(f"SHAM density fitted on lensing: n = {fitted_abundances[label]:.4e} (cMpc/h)^-3")

                # Legend label; overridden only for FLAMINGO, whose TeX label
                # differs from the plain-text name.
                plot_label = None
                
                if sim_type_name == 'IllustrisTNG':
                    stacker = SimulationStacker(sim_name, snapshot, z=redshift, 
                                                simType=sim_type_name)

                    if maskHaloes and npz_in is None:
                        # The cached masked maps are built around the stacked SHAM hosts;
                        # never let stackMap rebuild one around another sample.
                        require_masked_map(stacker, pType, projection, maskRadii, redshift, pixelSize,
                                           sim_selection['halo_abundance_target'] if sim_selection['use_subhalos'] else None)
                    radii0, profiles0 = (None, None) if npz_in is not None else stacker.stackMap(pType, filterType=filterType, minRadius=minRadius, maxRadius=maxRadius, # type: ignore
                                                         numRadii=nRadii, pixelSize=pixelSize,
                                                         save=saveField, load=loadField, radDistance=radDistance,
                                                         projection=projection, mask=maskHaloes, maskRad=maskRadii,
                                                         **sim_selection)

                    try:
                        OmegaBaryon = stacker.header['OmegaBaryon']
                        # Use IllustrisTNG cosmology for plot later.
                        cosmo = FlatLambdaCDM(H0=100 * stacker.header['HubbleParam'], Om0=stacker.header['Omega0'], Tcmb0=2.7255 * u.K, Ob0=OmegaBaryon)
                        
                        haloes = stacker.loadHalos()
                        haloMass = haloes['GroupMass']
                        
                        halo_mask = select_massive_halos(haloMass, 10**(13.22), 5e14) # TODO: make this configurable from user input
                        haloes['GroupMass'] = haloes['GroupMass'][halo_mask]
                        haloes['GroupRad'] = haloes['GroupRad'][halo_mask] # in kpc/h
                        R200C = np.mean(haloes['GroupRad']) # in kpc / h
                    except KeyError:
                        OmegaBaryon = 0.0456  # Default value for Illustris-1

                elif sim_type_name == 'SIMBA':
                    feedback = sim['feedback']
                    sim_name_show = sim_name + '_' + feedback
                    if verbose:
                        print(f"Processing feedback model: {feedback}")
                    
                    stacker = SimulationStacker(sim_name, snapshot, z=redshift,
                                                simType=sim_type_name, 
                                                feedback=feedback,
                                                ea_correction=sim.get('ea_correction', False))
                    
                    if maskHaloes and npz_in is None:
                        # The cached masked maps are built around the stacked SHAM hosts;
                        # never let stackMap rebuild one around another sample.
                        require_masked_map(stacker, pType, projection, maskRadii, redshift, pixelSize,
                                           sim_selection['halo_abundance_target'] if sim_selection['use_subhalos'] else None)
                    radii0, profiles0 = (None, None) if npz_in is not None else stacker.stackMap(pType, filterType=filterType, minRadius=minRadius, maxRadius=maxRadius, # type: ignore
                                                         numRadii=nRadii, pixelSize=pixelSize,
                                                         save=saveField, load=loadField, radDistance=radDistance,
                                                         projection=projection, mask=maskHaloes, maskRad=maskRadii,
                                                         **sim_selection)
                    
                    OmegaBaryon = 0.048  # Default value for SIMBA
                    sim_name = sim_name_show

                elif sim_type_name == 'FLAMINGO':
                    # feedback holds the FLAMINGO variant directory name
                    # ('L1_m9' is the fiducial run, i.e. name == feedback).
                    feedback = sim['feedback']
                    if verbose:
                        print(f"Processing feedback model: {feedback}")

                    stacker = SimulationStacker(sim_name, snapshot, z=redshift,
                                                simType=sim_type_name,
                                                feedback=feedback)

                    if maskHaloes and npz_in is None:
                        # The cached masked maps are built around the stacked SHAM hosts;
                        # never let stackMap rebuild one around another sample.
                        require_masked_map(stacker, pType, projection, maskRadii, redshift, pixelSize,
                                           sim_selection['halo_abundance_target'] if sim_selection['use_subhalos'] else None)
                    # A FLAMINGO run listed in two rows is stacked once per column.
                    cache_key = (feedback, snapshot, col_idx)
                    if npz_in is None and cache_key not in stack_cache:
                        stack_cache[cache_key] = stacker.stackMap(pType, filterType=filterType, minRadius=minRadius, maxRadius=maxRadius, # type: ignore
                                                             numRadii=nRadii, pixelSize=pixelSize,
                                                             save=saveField, load=loadField, radDistance=radDistance,
                                                             projection=projection, mask=maskHaloes, maskRad=maskRadii,
                                                             **sim_selection)
                    radii0, profiles0 = stack_cache.get(cache_key, (None, None))

                    OmegaBaryon = stacker.header['OmegaBaryon']
                    # '-' instead of '_' so the name is plain text
                    sim_name = f"FLAMINGO {feedback}".replace('_', '-')
                    # A FLAMINGO-only row's label already names the suite.
                    only_flamingo = all(st['sim_type'] == 'FLAMINGO'
                                        for st, r in zip(config['simulations'], suite_rows)
                                        if r == row_idx)
                    plot_label = flamingo_label(feedback, prefix=not only_flamingo)
                else:
                    raise ValueError(f"Unknown simulation type: {sim_type_name}")

                out_key = '/'.join(str(k) for k in (sim_type_name, sim['name'], sim.get('feedback')) if k is not None)
                if row_idx not in row_rad_arcmin:
                    # Saved by the earlier run if redrawing (and it has it).
                    rad_key = f'{out_key}/rad_mean_arcmin'
                    if npz_in is not None and rad_key in npz_in:
                        row_rad_arcmin[row_idx] = float(npz_in[rad_key])
                    else:
                        row_rad_arcmin[row_idx] = host_radius_arcmin(stacker, redshift, **sim_selection)
                    profiles_out[rad_key] = row_rad_arcmin[row_idx]

                # Plotting
                T_CMB = 2.7255
                v_c = 300000 / 299792458 # velocity over speed of light.

                col_key = f"mask{maskRadii:.0f}" if maskHaloes else 'unmasked'
                if npz_in is not None:
                    # Redraw: mean, standard error and size of the saved stack.
                    radii_plot = npz_in['radii_arcmin']
                    profiles_plot = npz_in[f'{out_key}/{col_key}_mean']
                    profiles_err = npz_in[f'{out_key}/{col_key}_sem']
                    n_objects = int(npz_in[f'{out_key}/n_objects'])
                    abundance = float(npz_in[f'{out_key}/abundance'])
                else:
                    radii_plot = radii0 * radDistance
                    profiles_plot = np.mean(profiles0, axis=1)
                    profiles_err = np.std(profiles0, axis=1) / np.sqrt(profiles0.shape[1])
                    n_objects = profiles0.shape[1]
                    # The SHAM density; a mass-cut stack has none.
                    _n = sim_selection['halo_abundance_target'] if sim_selection['use_subhalos'] else None
                    abundance = np.nan if _n is None else _n
                profiles_out[f'{out_key}/{col_key}_mean'] = profiles_plot
                profiles_out[f'{out_key}/{col_key}_sem'] = profiles_err
                profiles_out[f'{out_key}/n_objects'] = n_objects
                profiles_out[f'{out_key}/abundance'] = abundance
                profiles_out['radii_arcmin'] = radii_plot
                ax.plot(radii_plot, profiles_plot, label=plot_label or sim_name, color=colours[j], lw=2, marker='o')
                if plotErrorBars:
                    upper = profiles_plot + profiles_err
                    lower = profiles_plot - profiles_err
                    ax.fill_between(radii_plot,
                                    lower, 
                                    upper, 
                                    color=colours[j], alpha=0.2)

        # Plot data only on the unmasked (last) column
        if not maskHaloes and plot_config['plot_data']:
            data_path = plot_config['data_path']

            rad_key = plot_config.get('rad_key', 'RApArcmin')
            data_key = plot_config.get('data_key', 'pz1_act_dr6_fiducial')
            data_err_key = data_key + '_err'

            data = pd.read_csv(data_path)
            r_data = data[rad_key]
            profile_data = data[data_key]
            profile_err = data[data_err_key]
                    
            # Plot data on every row of the last column
            for row_idx in range(nRows):
                axes[row_idx, col_idx].errorbar(r_data, profile_data, yerr=profile_err, fmt='s', color='k', 
                                                 label=plot_config['data_label'], markersize=5, zorder=10)

    # Configure all subplots
    T_CMB = 2.7255
    v_c = 300000 / 299792458
    k = 1 / (T_CMB * v_c * 1e6)

    def forward_arcmin(arcmin):
        return arcmin_to_comoving(arcmin, redshift, cosmo)
    def inverse_arcmin(comoving):
        return comoving_to_arcmin(comoving, redshift, cosmo)

    
    for row_idx in range(nRows):
        for col_idx in range(nCols):
            ax = axes[row_idx, col_idx]
            
            if mask_configs[col_idx]['maskHaloes']:
                ax.axvline(row_rad_arcmin[row_idx] * mask_configs[col_idx]['maskRadii'], color='k', linestyle='--', lw=1)
            
            # Set x-label only on bottom row
            if row_idx == nRows - 1:
                ax.set_xlabel('R [arcmin]')
            
            # Set y-label only on leftmost column
            if col_idx == 0:
                ax.set_ylabel(r'Compton-$y$ [$\rm{arcmin}^2$]')
                # ax.set_ylabel(r'$T_{kSZ}$ [$\mu K \rm{arcmin}^2$]')

            # Set secondary x-axis on top row
            if row_idx == 0:
                secax_x = ax.secondary_xaxis('top',
                                             functions=(forward_arcmin,
                                                       inverse_arcmin))
                secax_x.set_xlabel('R [ckpc/h]')
            
            # Set secondary y-axis only on rightmost column
            if col_idx == 0:
                ax.legend(loc='upper left', fontsize=12)
            elif not mask_configs[col_idx]['maskHaloes'] and plot_config['plot_data']:
                # Only the data entry here; the simulations are labelled in
                # the first column.
                handles, labels = ax.get_legend_handles_labels()
                keep = [k for k, lab in enumerate(labels) if lab == plot_config['data_label']]
                ax.legend([handles[k] for k in keep], [labels[k] for k in keep],
                          loc='upper left', fontsize=12)
            
            ax.set_yscale(plot_config.get('yscale', 'log'))
            ax.set_xlim(0.0, 6.5)
            ax.grid(True)
            
            # Set column titles on top row
            if row_idx == 0:
                if mask_configs[col_idx]['maskHaloes']:
                    ax.set_title(f'Masked ($R_{{mask}} = {mask_configs[col_idx]["maskRadii"]:.0f} R_{{200m}}$)')
                else:
                    ax.set_title('No Masking')
    
    if showSuptitle:
        fig.suptitle(f'Stacked tSZ profiles, {filterType} filter, z={redshift}', fontsize=22)
    fig.tight_layout(rect=(0.03 * marginScale, 0, 1, 1))  # Leave space on left for row labels

    # Row labels, taken from the config so they cannot desync from the row
    # order, and centred on each row after tight_layout has fixed the layout.
    for row_idx, row_label in enumerate(row_labels):
        bbox = axes[row_idx, 0].get_position()
        fig.text(0.02 * marginScale, 0.5 * (bbox.y0 + bbox.y1), row_label,
                 fontsize=20, va='center', rotation=90, ha='center')
    fig.savefig(figPath / (f'{outStem}.{figType}' if unmasked_only
                           else f'{outStem}_masking_comparison.{figType}'), dpi=300) # type: ignore
    plt.close(fig)
    np.savez(figPath / f'{outStem}_profiles.npz', **profiles_out)
    
    print('Done!!! time taken = ', time.time() - t0, ' seconds')

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description='Process config.')
    parser.add_argument('-p', '--path2config', type=str, default='./configs/unbound_gas/tSZ_z05_CAP_masked.yaml', help='Path to the configuration file.')
    parser.add_argument('--from-npz', type=str, default=None,
                        help='Redraw from the profiles .npz of an earlier run instead of stacking.')
    parser.add_argument('--unmasked-only', action='store_true',
                        help='Stack and draw only the unmasked column (no masked maps needed).')
    # parser.add_argument("--set", nargs=2, action="append",
    #                     metavar=("KEY", "VALUE"),
    #                     help="Override with dotted.key  value")
    args = vars(parser.parse_args())
    print(f"Arguments: {args}")

    main(**args)