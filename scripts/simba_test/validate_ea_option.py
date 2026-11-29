"""validate_ea_option.py

Build and validate the SIMBA ElectronAbundance-corrected products that the
lensing x kSZ paper configs request (``ea_correction: true`` on the SIMBA entry
of ``configs/lensing/dsigma_lensing/``), through the stacker option
``SimulationStacker(ea_correction=True)``.

Checks (each printed as a final PASS/FAIL line; the exit code is non-zero if any fails):
  (a) the existing as-read SIMBA cache files of the snapshot (every product of
      that sim/feedback/snapshot without '_eacorr' in its name, in 2D, 3D and
      2D/masked) keep their names, sizes and mtimes, and none is added;
  (b) with the option off and no cache read or write, an in-memory rebuild of
      the as-read unbeamed ionized_gas product equals the cached file exactly
      (the default code path is untouched);
  (c) with the option on, the corrected products the paper configs request are
      built through ``SimulationStacker.makeMap`` with the configs' parameters
      and saved to their '_eacorr' cache names (re-read and compared after
      writing), so later figure runs (load_field: true) find them;
  (d) the option's unbeamed product equals the one built by the earlier
      in-memory wrapper (simba_ea_correction.simba_ea_corrected) on an
      option-off stacker (expect 0 or float round-off);
  (e) sum(corrected) / sum(as read, from the cache) per product, and the global
      ionized gas fraction (sum of the unbeamed ionized_gas field over the sum of
      the cached gas field of the same grid) as read -> corrected. Only snapshot
      125 (z = 0.5) has a numeric reference: both must be within 0.005 of the
      report's 0.795 -> 0.955 (docs/unbound_gas/simba_electron_abundance_report.md,
      Sect. 3.5). At z = 0.26 (snapshot 136) the fractions are only printed.

Particle loads: (b), (c) unbeamed, (d) and (c) beamed each read the gas
Coordinates, Masses and ElectronAbundance once (with the option on also
GrackleHI and GrackleHII): four full loads, one at a time.

Products are derived from the configs: every (particle_type, pixel_size,
beam_size) and (particle_type_2, pixel_size_2, beam_size_2) with an EA-dependent
particle type in the data, beamTest and noBeam configs of the redshift.

Usage (from scripts/, on a compute node; ~4 particle loads):
    python simba_test/validate_ea_option.py --redshift 0.5
    python simba_test/validate_ea_option.py --redshift 0.26
    python simba_test/validate_ea_option.py --redshift 0.5 --dry-run   # paths and preflight only
Add --overwrite to rebuild corrected files that already exist.
"""

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u

sys.path.append('../src/')
sys.path.append('simba_test/')
from utils import comoving_to_arcmin  # type: ignore
from stacker import SimulationStacker  # type: ignore
from loadIO import EA_DEPENDENT_PTYPES, EA_CORRECTION_TAG, _get_data_filepath  # type: ignore

sys.path.append('../../illustrisPython/')
try:
    import illustris_python as il  # type: ignore  # noqa: F401 (needed by stacker internals)
except ImportError:
    pass

CONFIG_DIR = Path('configs/lensing/dsigma_lensing')
TAGS = {0.5: 'z05', 0.26: 'z026'}
# Report Sect. 3.5, m100n1024 s50 snapshot 125: global ionized/gas as read -> corrected.
REPORT_FRACTIONS = {125: (0.795, 0.955)}
FRACTION_TOL = 0.005


def _beam(value):
    """makeMap treats a zero beam as no beam."""
    return None if value in (None, 0, 0.0) else float(value)


def simba_entry(config: dict, path: Path) -> dict:
    """The single SIMBA entry of a config's simulations block."""
    entries = [s for g in config.get('simulations', []) if g['sim_type'] == 'SIMBA' for s in g['sims']]
    if len(entries) != 1:
        raise ValueError(f'{path}: expected one SIMBA entry, found {len(entries)}')
    return entries[0]


def requested_products(redshift: float) -> tuple:
    """SIMBA entry, stack settings and EA-dependent products of the redshift's configs.

    Returns:
        (entry, z, projection, mask_radii, products) with products a sorted list
        of (pType, pixel_size, beam_size or None).
    """
    tag = TAGS[redshift]
    names = [f'mass_ratio_data_{tag}.yaml', f'mass_ratio_beamTest_{tag}.yaml',
             f'mass_ratio_noBeam_{tag}.yaml', f'mass_ratio_noBeam_{tag}_baryon.yaml']
    entry, settings, products = None, None, set()
    for name in names:
        path = CONFIG_DIR / name
        with open(path) as f:
            config = yaml.safe_load(f)
        sim = simba_entry(config, path)
        if not sim.get('ea_correction', False):
            raise ValueError(f'{path}: the SIMBA entry does not set ea_correction: true')
        stack = config['stack']
        if stack.get('stack_field', False) or stack.get('mask_haloes', False):
            raise ValueError(f'{path}: expected map stacking without halo masks')
        z = sim.get('redshift', stack.get('redshift', redshift))
        these = (z, stack.get('projection', 'xy'), stack.get('mask_radii', 3.0))
        if entry is None:
            entry, settings = sim, these
        elif sim != entry or these != settings:
            raise ValueError(f'{path}: SIMBA entry or stack settings differ from {names[0]}')
        for suffix in ('', '_2'):
            p_type = stack.get('particle_type' + suffix)
            if p_type in EA_DEPENDENT_PTYPES:
                products.add((p_type, float(stack['pixel_size' + suffix]),
                              _beam(stack.get('beam_size' + suffix))))
    z, projection, mask_radii = settings
    return entry, z, projection, mask_radii, sorted(products, key=lambda p: (p[2] is None, p))


def product_path(stacker: SimulationStacker, p_type: str, pixel_size: float, beam_size,
                 projection: str, z: float, ea_correction: bool) -> Path:
    """Cache file makeMap(save=True) writes for this product (map if beamed, else field)."""
    cosmo = FlatLambdaCDM(H0=100 * stacker.header['HubbleParam'], Om0=stacker.header['Omega0'],
                          Tcmb0=2.7255 * u.K)
    theta_arcmin = comoving_to_arcmin(stacker.header['BoxSize'], z, cosmo=cosmo)
    n_pixels = np.ceil(theta_arcmin / pixel_size).astype(int)   # as in makeMap
    data_type = 'map' if beam_size is not None else 'field'
    return _get_data_filepath(stacker.simType, stacker.sim, stacker.snapshot, stacker.feedback,
                              p_type, n_pixels, projection, data_type, '2D',
                              base_path=stacker.base_path, ea_correction=ea_correction)


def snapshot_as_read_files(stacker: SimulationStacker) -> dict:
    """name -> (size, mtime_ns) of every non-'_eacorr' cache file of this snapshot."""
    root = Path(stacker.base_path) / stacker.simType / 'products'
    prefix = f'{stacker.sim}_{stacker.feedback}_{stacker.snapshot}_'
    out = {}
    for sub in ('2D', '3D', '2D/masked', '3D/masked'):
        folder = root / sub
        if not folder.is_dir():
            continue
        for path in folder.glob(prefix + '*'):
            if EA_CORRECTION_TAG not in path.name:
                st = path.stat()
                out[str(path)] = (st.st_size, st.st_mtime_ns)
    return out


def label(product: tuple) -> str:
    p_type, pixel_size, beam_size = product
    return f"{p_type} {pixel_size}' " + (f"beam {beam_size}'" if beam_size else 'no beam')


def main(redshift: float, overwrite: bool, dry_run: bool) -> int:
    t0 = time.time()
    results = {}   # check -> (passed, message)

    entry, z, projection, mask_radii, products = requested_products(redshift)
    print(f"SIMBA entry: {entry}; z = {z}, projection {projection}")
    print('Products requested by the paper configs:', [label(p) for p in products])

    st_on = SimulationStacker(entry['name'], entry['snapshot'], z=z, simType='SIMBA',
                              feedback=entry['feedback'], ea_correction=True)
    st_off = SimulationStacker(entry['name'], entry['snapshot'], z=z, simType='SIMBA',
                               feedback=entry['feedback'], ea_correction=False)

    paths = {p: (product_path(st_off, *p, projection, z, False),
                 product_path(st_on, *p, projection, z, True)) for p in products}
    for p, (read_path, corr_path) in paths.items():
        print(f"  {label(p)}:\n    as read   {read_path} (exists: {read_path.exists()})"
              f"\n    corrected {corr_path} (exists: {corr_path.exists()})")

    unbeamed = [p for p in products if p[2] is None and p[0] == 'ionized_gas']
    beamed = [p for p in products if p not in unbeamed]
    if len(unbeamed) != 1:
        print(f'ERROR: expected one unbeamed ionized_gas product, found {unbeamed}')
        return 2
    p_unb = unbeamed[0]
    gas_path = product_path(st_off, 'gas', p_unb[1], None, projection, z, False)
    print(f"  gas field for the global fraction: {gas_path} (exists: {gas_path.exists()})")

    # Preflight: fail before any particle load.
    missing = [str(r) for r, _ in paths.values() if not r.exists()]
    if missing:
        print('ERROR: as-read cache files needed for (b)/(e) are missing:', missing)
        return 2
    existing = [str(c) for _, c in paths.values() if c.exists()]
    if existing and not overwrite:
        print('ERROR: corrected files exist; refusing to overwrite (pass --overwrite):', existing)
        return 2
    if dry_run:
        print('Dry run: preflight passed, nothing built.')
        return 0

    before = snapshot_as_read_files(st_off)
    print(f"(a) recorded {len(before)} as-read cache files of this snapshot")
    built = {}

    def make(stacker, product, save):
        p_type, pixel_size, beam_size = product
        return stacker.makeMap(p_type, z=z, projection=projection, beamSize=beam_size,
                               pixelSize=pixel_size, save=save, load=False,
                               mask=False, maskRad=mask_radii)

    try:
        # (b) option off, in memory, against the as-read cache.
        try:
            t = time.time()
            rebuilt = make(st_off, p_unb, save=False)
            cached = np.load(paths[p_unb][0])
            diff = float(np.max(np.abs(rebuilt - cached)))
            results['b'] = (diff == 0.0, f"as-read {label(p_unb)} rebuilt vs cache: max|diff| = {diff:.3e} "
                                         f"(sum ratio {rebuilt.sum() / cached.sum():.10f}; {time.time() - t:.0f} s)")
            del rebuilt, cached
        except Exception as e:  # noqa: BLE001
            results['b'] = (False, f'error: {e!r}')
        gc.collect()

        # (c) option on: build and save each product; the unbeamed one first so (d) can use it.
        written, c_ok, c_msgs = [], True, []
        for product in [p_unb] + beamed:
            try:
                t = time.time()
                arr = make(st_on, product, save=True)
                corr_path = paths[product][1]
                reread = np.load(corr_path)
                same = reread.shape == arr.shape and np.array_equal(reread, arr)
                c_ok &= same
                built[product] = arr
                written.append(str(corr_path))
                c_msgs.append(f"{label(product)} -> {corr_path} shape {arr.shape}, "
                              f"re-read identical: {same} ({time.time() - t:.0f} s)")
                del reread
            except Exception as e:  # noqa: BLE001
                c_ok = False
                c_msgs.append(f'{label(product)}: error: {e!r}')
            gc.collect()

            if product == p_unb:
                # (d) the earlier wrapper route, on the option-off stacker.
                try:
                    from simba_ea_correction import simba_ea_corrected  # type: ignore
                    assert not st_off.ea_correction
                    t = time.time()
                    with simba_ea_corrected(True):
                        wrapped = make(st_off, p_unb, save=False)
                    new = built[p_unb]
                    rel = float(np.max(np.abs(new - wrapped)) / np.max(np.abs(wrapped)))
                    results['d'] = (rel <= 1e-6, f"{label(p_unb)} option vs wrapper: max|diff|/max = {rel:.3e} "
                                                 f"({time.time() - t:.0f} s)")
                    del wrapped
                except Exception as e:  # noqa: BLE001
                    results['d'] = (False, f'error: {e!r}')
                gc.collect()
        results['c'] = (c_ok and len(written) == len(products), '; '.join(c_msgs))
        print('Corrected files written:')
        for w in written:
            print('   ', w)

        # (e) sums and the global ionized gas fraction.
        try:
            msgs = []
            for product, arr in built.items():
                cached = np.load(paths[product][0])
                msgs.append(f"{label(product)}: sum(corrected)/sum(as read) = "
                            f"{arr.sum(dtype=np.float64) / cached.sum(dtype=np.float64):.4f}")
            e_ok = len(built) == len(products)
            if gas_path.exists() and p_unb in built:
                gas_sum = np.load(gas_path).sum(dtype=np.float64)
                f_read = np.load(paths[p_unb][0]).sum(dtype=np.float64) / gas_sum
                f_corr = built[p_unb].sum(dtype=np.float64) / gas_sum
                msgs.append(f"global ionized/gas: {f_read:.4f} -> {f_corr:.4f}")
                ref = REPORT_FRACTIONS.get(entry['snapshot'])
                if ref is not None:
                    within = abs(f_read - ref[0]) < FRACTION_TOL and abs(f_corr - ref[1]) < FRACTION_TOL
                    e_ok &= within
                    msgs.append(f"report {ref[0]} -> {ref[1]}, within {FRACTION_TOL}: {within}")
            else:
                e_ok &= entry['snapshot'] not in REPORT_FRACTIONS
                msgs.append(f'no gas field at {gas_path}: global fraction not computed')
            results['e'] = (e_ok, '; '.join(msgs))
        except Exception as e:  # noqa: BLE001
            results['e'] = (False, f'error: {e!r}')
    finally:
        # (a) the as-read caches are untouched.
        after = snapshot_as_read_files(st_off)
        changed = sorted(k for k in before if after.get(k) != before[k])
        added = sorted(set(after) - set(before))
        results['a'] = (not changed and not added,
                        f"{len(before)} as-read files; changed or removed: {changed}; added: {added}")

    print(f"\nTotal time {time.time() - t0:.0f} s")
    for check in 'abcde':
        if check in results:
            ok, msg = results[check]
            print(f"{'PASS' if ok else 'FAIL'} ({check}) {msg}")
        else:
            print(f"FAIL ({check}) not run")
    n_fail = sum(1 for c in 'abcde' if not results.get(c, (False,))[0])
    print('OVERALL', 'PASS' if n_fail == 0 else f'FAIL ({n_fail} checks)')
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--redshift', type=float, required=True, choices=sorted(TAGS))
    parser.add_argument('--overwrite', action='store_true',
                        help='rebuild and replace corrected files that already exist')
    parser.add_argument('--dry-run', action='store_true',
                        help='print the products and paths and run the preflight only (reads the '
                             'snapshot header, no particles)')
    args = parser.parse_args()
    sys.exit(main(args.redshift, args.overwrite, args.dry_run))
