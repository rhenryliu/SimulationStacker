"""Tests for the mass-weighted galaxy samples of ``make_ck_spectra.py``.

The weighted samples (``docs/cross_corr/predictions/2026-11-21_mstar_weighted.md``)
change one thing in the Round 3A machinery: the galaxy map is deposited with
per-galaxy weights instead of unit counts.  Three things must then be right,
and each would fail silently:

1. **The weights.**  ``w = M^p`` and ``w = M^p + M_min^p`` with ``M_min`` the
   mean linear mass of the objects at or below the floor quantile, as the
   ThumbStack data side defines it.
2. **The Poisson level.**  For a weighted deposit it is ``area / N_eff`` with
   ``N_eff = (sum w)^2 / sum w^2``, and the self-pair term of a filtered auto
   is ``K(0) / nbar_eff``; both are checked against direct computations.
3. **The wiring of** ``build_samples``.  Without weightings the samples are
   exactly the Round 3A ones; a constant weight reproduces the base sample
   bit for bit; the weights come from the right catalogue column.

Run with::

    cd tests/
    pytest test_mstar_weighted.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.fft

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts' / 'cross_corr'))

import rprofiles as rp  # noqa: E402
import round3a_lib as lib  # noqa: E402
import make_ck_spectra as mck  # noqa: E402

PIXEL = 0.2
WIDTH = 0.02


# ---------------------------------------------------------------------------
# A small synthetic catalogue and a stand-in for SimulationStacker
# ---------------------------------------------------------------------------

LBOX = 100000.0      # ckpc/h: 100 cMpc/h, so 5e-4 selects 500 galaxies
N_SUB = 3000
N_HALO = 800


class FakeStacker:
    """The two attributes ``build_samples`` uses: a header and the halos."""

    def __init__(self, halos):
        self.header = {'BoxSize': LBOX}
        self._halos = halos

    def loadHalos(self):
        return self._halos


@pytest.fixture(scope='module')
def catalogue():
    """Uniform positions, lognormal stellar and host masses, random hosts."""
    rng = np.random.default_rng(20261121)
    subhalos = {
        'SubhaloPos': rng.uniform(0.0, LBOX, size=(N_SUB, 3)),
        'SubhaloMStar': 10.0 ** rng.normal(10.8, 0.4, size=N_SUB),
        'SubhaloGrNr': rng.integers(0, N_HALO, size=N_SUB),
    }
    halos = {'GroupMass': 10.0 ** rng.uniform(12.0, 14.5, size=N_HALO)}
    return subhalos, halos


def r3cfg(**extra):
    """A Round 3A config block with an alternative density."""
    cfg = {'alt_abundance_target': 1e-3, 'mass_split': True}
    cfg.update(extra)
    return cfg


STACK_CFG = {'halo_abundance_target': 5e-4, 'parent_mass_upper': 5e14}
NPIX = 128


# ---------------------------------------------------------------------------
# 1. The weights
# ---------------------------------------------------------------------------

class TestGalaxyWeights:

    def test_power_law_shape_and_normalization(self):
        m = np.array([1.0, 8.0, 27.0, 64.0])
        w, m_min = lib.galaxy_weights(m, 2.0 / 3.0)
        np.testing.assert_allclose(w / w[0], [1.0, 4.0, 9.0, 16.0])
        assert w.mean() == pytest.approx(1.0)
        assert np.isnan(m_min)

    def test_floor_matches_the_data_definition(self):
        rng = np.random.default_rng(3)
        m = 10.0 ** rng.normal(11.0, 0.3, size=1000)
        w, m_min = lib.galaxy_weights(m, 2.0 / 3.0, floor_fraction=0.10)
        # checks/mstarweight_floor_values.py: mean of 10^logm at or below
        # the q quantile of logm (the quantile commutes with the log).
        logm = np.log10(m)
        low = logm[logm <= np.quantile(logm, 0.10)]
        assert m_min == pytest.approx(np.mean(10.0 ** low), rel=1e-12)
        raw = m ** (2.0 / 3.0) + m_min ** (2.0 / 3.0)
        np.testing.assert_allclose(w, raw / raw.mean(), rtol=1e-12)

    def test_floor_flattens_the_weights(self):
        m = 10.0 ** np.linspace(10.5, 12.0, 200)
        w0, _ = lib.galaxy_weights(m, 2.0 / 3.0)
        w1, _ = lib.galaxy_weights(m, 2.0 / 3.0, floor_fraction=0.10)
        assert lib.effective_number(w1) > lib.effective_number(w0)

    @pytest.mark.parametrize('bad', [np.array([1.0, 0.0]),
                                     np.array([1.0, np.nan]),
                                     np.array([])])
    def test_rejects_non_positive_masses(self, bad):
        with pytest.raises(ValueError):
            lib.galaxy_weights(bad, 1.0)

    @pytest.mark.parametrize('q', [0.0, 1.0, 1.5])
    def test_rejects_bad_floor_fraction(self, q):
        with pytest.raises(ValueError):
            lib.galaxy_weights(np.array([1.0, 2.0, 3.0]), 1.0,
                               floor_fraction=q)

    def test_effective_number(self):
        assert lib.effective_number(np.ones(17)) == pytest.approx(17.0)
        assert lib.effective_number(np.array([1.0, 1.0, 2.0])) == \
            pytest.approx(16.0 / 6.0)

    def test_parse_power(self):
        assert mck.parse_power('2/3') == pytest.approx(2.0 / 3.0)
        assert mck.parse_power(1) == 1.0
        assert mck.parse_power(0.5) == 0.5


# ---------------------------------------------------------------------------
# 2. The Poisson level and the self-pair term of a weighted deposit
# ---------------------------------------------------------------------------

def weighted_points(n_pix, n_obj, seed):
    """Unclustered points in distinct pixels with strongly varying weights."""
    rng = np.random.default_rng(seed)
    flat = rng.choice(n_pix * n_pix, size=n_obj, replace=False)
    i, j = np.unravel_index(flat, (n_pix, n_pix))
    w = 10.0 ** rng.uniform(0.0, 1.5, size=n_obj)
    grid = np.zeros((n_pix, n_pix))
    grid[i, j] = w
    return grid, i, j, w


class TestWeightedShotNoise:

    def test_poisson_level_is_area_over_n_eff(self):
        n = 256
        grid, _, _, w = weighted_points(n, 4000, seed=11)
        n_eff = lib.effective_number(w)
        assert n_eff / w.size < 0.6       # the test must tell N_eff from N
        binning = lib.ModeBinning(n, PIXEL, WIDTH)
        F = scipy.fft.rfft2(rp.to_overdensity(grid))
        p = binning.cross_power(F, F)
        good = binning.counts > 0
        level = (np.sum(p[good] * binning.counts[good])
                 / binning.counts[good].sum())
        # Parseval, exactly, for points in distinct pixels: the mode average
        # is area (1/N_eff - 1/n^2); the 1/n^2 is the removed mean (k = 0).
        assert level == pytest.approx(
            binning.area * (1.0 / n_eff - 1.0 / (n * n)), rel=1e-10)
        # ... and area/N would be wrong by a factor of two or more.
        assert binning.area / w.size < 0.6 * level

    def test_self_pair_term_uses_n_eff(self):
        # Y_gg with K(0)/nbar_eff removed equals the raw amplitude minus the
        # explicit i = j sum over points, (1/n^2) sum_i K(0) (w_i/mu)^2.
        n = 64
        grid, _, _, w = weighted_points(n, 60, seed=5)
        npix2 = float(n * n)
        nbar_eff = lib.effective_number(w) / npix2
        delta = rp.to_overdensity(grid)
        radii = [1.0, 1.5]
        sub = rp.compute_Y_matrix({'g': delta}, PIXEL, radii=radii, dr=0.75,
                                  nbar_pix=nbar_eff, n_jk_side=2)
        mu = w.sum() / npix2
        for k, R in enumerate(radii):
            kern = rp.build_aperture_kernel(n, PIXEL, R, 'DSigma', 0.75)
            spec = scipy.fft.rfft2(kern)
            filtered = scipy.fft.irfft2(scipy.fft.rfft2(delta) * spec,
                                        s=(n, n))
            raw = float(np.mean(filtered * delta))
            self_term = float(kern[0, 0]) * np.sum((w / mu) ** 2) / npix2
            assert rp.get_Y(sub, 'DSigma', 'g', 'g')[k] == pytest.approx(
                raw - self_term, rel=1e-10, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. The wiring of build_samples
# ---------------------------------------------------------------------------

def build(catalogue, cfg):
    subhalos, halos = catalogue
    return mck.build_samples(FakeStacker(halos), subhalos, 'yz', NPIX,
                             STACK_CFG, cfg, verbose=False)


class TestBuildSamples:

    def test_default_is_round3a(self, catalogue):
        samples = build(catalogue, r3cfg())
        assert list(samples) == ['fid', 'alt', 'lo', 'hi']
        for s in samples.values():
            assert 'n_eff' not in s
            assert s['nbar_pix'] == s['map'].sum() / float(NPIX * NPIX)
        assert samples['fid']['n_gal'] == 500
        assert samples['alt']['n_gal'] == 1000

    def test_constant_weight_reproduces_the_base(self, catalogue):
        cfg = r3cfg(weighted_samples=['fid', 'alt'],
                    weightings={'one': {'quantity': 'mstar', 'power': 0}})
        samples = build(catalogue, cfg)
        for base in ('fid', 'alt'):
            s = samples[f'{base}_one']
            np.testing.assert_array_equal(s['map'], samples[base]['map'])
            assert s['n_gal'] == samples[base]['n_gal']
            assert s['n_eff'] == pytest.approx(samples[base]['n_gal'],
                                               rel=1e-12)
            assert s['nbar_pix'] == pytest.approx(samples[base]['nbar_pix'],
                                                  rel=1e-12)

    def test_weights_come_from_the_right_columns(self, catalogue):
        subhalos, halos = catalogue
        cfg = r3cfg(mass_split=False, weighted_samples=['fid'],
                    weightings={'ms23': {'quantity': 'mstar', 'power': '2/3'},
                                'mh': {'quantity': 'host_mass',
                                       'power': 1}})
        samples = build(catalogue, cfg)
        assert list(samples) == ['fid', 'alt', 'fid_ms23', 'fid_mh']
        _, idx = rp.make_galaxy_field(FakeStacker(halos), 'yz', NPIX, 5e-4,
                                      parent_mass_upper=5e14,
                                      subhalos=subhalos)
        expected = {
            'fid_ms23': subhalos['SubhaloMStar'][idx] ** (2.0 / 3.0),
            'fid_mh': halos['GroupMass'][subhalos['SubhaloGrNr'][idx]]}
        npix2 = float(NPIX * NPIX)
        for name, raw in expected.items():
            w = raw / raw.mean()
            s = samples[name]
            ref = mck.deposit_galaxies(subhalos, idx, 'yz', NPIX, LBOX,
                                       weights=w)
            np.testing.assert_allclose(s['map'], ref, rtol=1e-12, atol=0)
            assert s['map'].sum() == pytest.approx(idx.size, rel=1e-12)
            assert s['n_eff'] == pytest.approx(lib.effective_number(raw),
                                               rel=1e-12)
            assert s['nbar_pix'] == pytest.approx(s['n_eff'] / npix2,
                                                  rel=1e-12)
            assert s['n_gal'] == idx.size
            assert s['n_eff'] < s['n_gal']

    def test_floor_is_recorded(self, catalogue):
        cfg = r3cfg(mass_split=False, weighted_samples=['alt'],
                    weightings={'f': {'quantity': 'mstar', 'power': '2/3',
                                      'floor_fraction': 0.1}})
        s = build(catalogue, cfg)['alt_f']
        assert np.isfinite(s['log10_m_min'])
        assert 'M_min' in s['weighting']

    def test_unknown_base_or_quantity_raises(self, catalogue):
        with pytest.raises(KeyError):
            build(catalogue, r3cfg(
                alt_abundance_target=None, weighted_samples=['alt'],
                weightings={'x': {'quantity': 'mstar', 'power': 1}}))
        with pytest.raises(ValueError):
            build(catalogue, r3cfg(
                weightings={'x': {'quantity': 'stellar', 'power': 1}}))
        with pytest.raises(ValueError):
            build(catalogue, r3cfg(
                weighted_samples=['fid', 'fid'],
                weightings={'x': {'quantity': 'mstar', 'power': 1}}))

    def test_deposit_rejects_misaligned_weights(self, catalogue):
        subhalos, _ = catalogue
        with pytest.raises(ValueError):
            mck.deposit_galaxies(subhalos, np.arange(10), 'yz', NPIX, LBOX,
                                 weights=np.ones(9))
