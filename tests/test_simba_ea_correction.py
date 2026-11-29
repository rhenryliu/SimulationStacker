"""Tests of the SIMBA ElectronAbundance correction option (no snapshot data needed).

Covers ``mapMaker.simba_electron_abundance`` (the formula), the way the field
builders pick it up (``electron_abundance``, ``ionized_gas_keys``,
``ionized_gas_masses``), and the cache naming of ``SimulationStacker`` with
``ea_correction`` off (byte-identical to the names before the option existed)
and on ('_eacorr' after the particle type for EA-dependent types only).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))

import loadIO  # noqa: E402
import mapMaker  # noqa: E402
import stacker as stacker_module  # noqa: E402

X_H = 0.76
NE_CAP = 1.0 + 2.0 * (1.0 - X_H) / (4.0 * X_H)   # 1.15789...

EA_TYPES = ['ionized_gas', 'neutral_gas', 'tau', 'kSZ', 'tSZ']
PLAIN_TYPES = ['total', 'baryon', 'DM', 'Stars', 'gas']


# --------------------------------------------------------------------------- #
# The formula                                                                  #
# --------------------------------------------------------------------------- #

def test_cap_value():
    assert mapMaker.SIMBA_EA_NE_CAP == pytest.approx(NE_CAP, rel=0, abs=1e-15)
    assert mapMaker.SIMBA_EA_NE_CAP == pytest.approx(1.1578947368421053, rel=1e-15)


def test_per_h_class_unchanged():
    """GrackleHI + GrackleHII = 1 (per-H species): EA is returned as stored."""
    ea = np.array([0.0, 1e-4, 0.25, 0.5, 1.0, 1.125, 1.15], dtype=np.float32)
    hi = np.array([1.0, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0], dtype=np.float32)
    hii = (1.0 - hi).astype(np.float32)   # dyadic values: the sum is exactly 1
    out = mapMaker.simba_electron_abundance(ea, hi, hii)
    np.testing.assert_array_equal(out, ea)

    rng = np.random.default_rng(1)
    hi_r = rng.uniform(0, 1, 1000)
    ea_r = rng.uniform(0, 1.15, 1000)
    out_r = mapMaker.simba_electron_abundance(ea_r, hi_r, 1.0 - hi_r)
    np.testing.assert_allclose(out_r, ea_r, rtol=1e-14, atol=0)


@pytest.mark.parametrize('Z', [0.0, 0.0134, 0.03])
def test_mass_fraction_class_divided(Z):
    """GrackleHI + GrackleHII = X_H (1 - Z) (mass fractions): EA / (X_H (1 - Z))."""
    rng = np.random.default_rng(2)
    h_frac = X_H * (1.0 - Z)
    frac_ion = rng.uniform(0, 1, 500)
    hi = h_frac * (1.0 - frac_ion)
    hii = h_frac * frac_ion
    ea = rng.uniform(0, 0.8, 500)             # keeps EA / h_frac below the cap
    out = mapMaker.simba_electron_abundance(ea, hi, hii)
    np.testing.assert_allclose(out, ea / h_frac, rtol=1e-14, atol=0)
    assert np.all(out <= NE_CAP)


def test_fully_ionised_grackle_value():
    """Dust-free fully ionized primordial gas stores X_H + Y/2 = 0.88 -> 1 + 2y."""
    ea = np.array([X_H + (1 - X_H) / 2])
    out = mapMaker.simba_electron_abundance(ea, np.array([0.0]), np.array([X_H]))
    np.testing.assert_allclose(out, NE_CAP, rtol=1e-14)


def test_cap():
    ea = np.array([1.2, 2.0, 5.0], dtype=np.float32)
    one = np.ones(3, dtype=np.float32)
    out = mapMaker.simba_electron_abundance(ea, 0 * one, one)
    np.testing.assert_array_equal(out, np.full(3, NE_CAP, dtype=np.float32))
    # Mass-fraction normalisation pushing past the cap is capped too.
    out2 = mapMaker.simba_electron_abundance(ea[:1], 0 * one[:1], 0.5 * one[:1])
    assert out2[0] == np.float32(NE_CAP)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_dtype_follows_ea(dtype):
    ea = np.array([0.3, 0.7], dtype=dtype)
    hi = np.array([0.2, 0.1], dtype=np.float32)
    hii = np.array([0.5, 0.6], dtype=np.float32)
    out = mapMaker.simba_electron_abundance(ea, hi, hii)
    assert out.dtype == dtype
    expected = np.minimum(ea.astype(np.float64) / (hi.astype(np.float64) + hii.astype(np.float64)),
                          NE_CAP).astype(dtype)
    np.testing.assert_array_equal(out, expected)


def test_matches_simba_test_wrapper_formula():
    """Same numbers as scripts/simba_test/simba_ea_correction.corrected_electron_abundance."""
    sys.path.insert(0, os.path.join(HERE, '..', 'scripts', 'simba_test'))
    import simba_ea_correction  # type: ignore
    rng = np.random.default_rng(3)
    ea = rng.uniform(0, 1.3, 2000).astype(np.float32)
    hi = rng.uniform(0, 0.8, 2000).astype(np.float32)
    hii = rng.uniform(0.01, 0.8, 2000).astype(np.float32)
    np.testing.assert_array_equal(
        mapMaker.simba_electron_abundance(ea, hi, hii),
        simba_ea_correction.corrected_electron_abundance(ea, hi, hii))


# --------------------------------------------------------------------------- #
# How the field builders pick it up                                            #
# --------------------------------------------------------------------------- #

def _fake_gas_stacker(ea_correction):
    return SimpleNamespace(simType='SIMBA', header={'HubbleParam': 0.68}, z=0.5,
                           ea_correction=ea_correction)


def test_ionized_gas_keys():
    assert mapMaker.ionized_gas_keys('SIMBA') == ['Masses', 'ElectronAbundance']
    assert mapMaker.ionized_gas_keys('IllustrisTNG') == ['Masses', 'ElectronAbundance']
    assert mapMaker.ionized_gas_keys('SIMBA', False) == ['Masses', 'ElectronAbundance']
    assert mapMaker.ionized_gas_keys('SIMBA', True) == ['Masses', 'ElectronAbundance',
                                                        'GrackleHI', 'GrackleHII']
    assert mapMaker.ionized_gas_keys('FLAMINGO') == ['Masses', 'Densities', 'ElectronNumberDensities']


def test_electron_abundance_off_returns_stored_array():
    ea = np.array([0.5, 0.88], dtype=np.float32)
    particles = {'ElectronAbundance': ea}
    assert mapMaker.electron_abundance(particles, _fake_gas_stacker(False)) is ea
    # An object without the attribute (old-style stacker) also reads EA as stored.
    assert mapMaker.electron_abundance(particles, SimpleNamespace()) is ea


def test_electron_abundance_on_requires_species():
    particles = {'ElectronAbundance': np.array([0.5], dtype=np.float32)}
    with pytest.raises(ValueError, match='GrackleHI'):
        mapMaker.electron_abundance(particles, _fake_gas_stacker(True))


def test_ionized_gas_masses_on_off():
    m = np.array([1.0, 2.0, 3.0], dtype=np.float32)         # 1e10 Msun/h
    ea = np.array([1.1, 0.88, 0.3], dtype=np.float32)
    hi = np.array([0.0, 0.0, 0.5], dtype=np.float32)
    hii = np.array([1.0, X_H, 0.5], dtype=np.float32)        # per H, mass fraction, per H
    particles = {'Masses': m, 'ElectronAbundance': ea, 'GrackleHI': hi, 'GrackleHII': hii}
    mu_fac = X_H * 2.0 / (1.0 + X_H)                         # 0.8636

    # rtol 1e-6: ionized_gas_masses forms x_e * X_H in the float32 of the stored EA.
    off = mapMaker.ionized_gas_masses(particles, _fake_gas_stacker(False))
    np.testing.assert_allclose(off, mu_fac * ea.astype(np.float64) * m * 1e10, rtol=1e-6)

    on = mapMaker.ionized_gas_masses(particles, _fake_gas_stacker(True))
    xe = mapMaker.simba_electron_abundance(ea, hi, hii).astype(np.float64)
    np.testing.assert_allclose(on, mu_fac * xe * m * 1e10, rtol=1e-6)
    # Per-H particles unchanged, the mass-fraction one divided by X_H (0.88 -> 1 + 2y).
    np.testing.assert_allclose(on[[0, 2]], off[[0, 2]], rtol=1e-12)
    np.testing.assert_allclose(on[1] / off[1], NE_CAP / 0.88, rtol=1e-6)


# --------------------------------------------------------------------------- #
# Cache naming and in-memory keys                                              #
# --------------------------------------------------------------------------- #

# The ten load/save requests made by the call sequence in _requests(), as the
# code gave them BEFORE the option existed (captured 2026-11-29 from the then
# HEAD, aebfeee). {p} is the particle type.
_SIMBA_BEFORE = [
    ('load', '/ROOT/SIMBA/products/2D/m100n1024_s50_125_{p}_521_yz_map.npy'),
    ('load', '/ROOT/SIMBA/products/2D/m100n1024_s50_125_{p}_521_yz.npy'),
    ('save', '/ROOT/SIMBA/products/2D/m100n1024_s50_125_{p}_521_yz_map.npy'),
    ('load', '/ROOT/SIMBA/products/2D/m100n1024_s50_125_{p}_1301_yz_map.npy'),
    ('load', '/ROOT/SIMBA/products/2D/m100n1024_s50_125_{p}_1301_yz.npy'),
    ('save', '/ROOT/SIMBA/products/2D/m100n1024_s50_125_{p}_1301_yz.npy'),
    ('load', '/ROOT/SIMBA/products/2D/m100n1024_s50_125_{p}_64_xy.npy'),
    ('save', '/ROOT/SIMBA/products/2D/m100n1024_s50_125_{p}_64_xy.npy'),
    ('load', '/ROOT/SIMBA/products/3D/m100n1024_s50_125_{p}_32.npy'),
    ('save', '/ROOT/SIMBA/products/3D/m100n1024_s50_125_{p}_32.npy'),
]
_TNG_BEFORE = [
    ('load', '/ROOT/IllustrisTNG/products/2D/TNG300-1_67_{p}_521_yz_map.npy'),
    ('load', '/ROOT/IllustrisTNG/products/2D/TNG300-1_67_{p}_521_yz.npy'),
    ('save', '/ROOT/IllustrisTNG/products/2D/TNG300-1_67_{p}_521_yz_map.npy'),
    ('load', '/ROOT/IllustrisTNG/products/2D/TNG300-1_67_{p}_1301_yz_map.npy'),
    ('load', '/ROOT/IllustrisTNG/products/2D/TNG300-1_67_{p}_1301_yz.npy'),
    ('save', '/ROOT/IllustrisTNG/products/2D/TNG300-1_67_{p}_1301_yz.npy'),
    ('load', '/ROOT/IllustrisTNG/products/2D/TNG300-1_67_{p}_64_xy.npy'),
    ('save', '/ROOT/IllustrisTNG/products/2D/TNG300-1_67_{p}_64_xy.npy'),
    ('load', '/ROOT/IllustrisTNG/products/3D/TNG300-1_67_{p}_32.npy'),
    ('save', '/ROOT/IllustrisTNG/products/3D/TNG300-1_67_{p}_32.npy'),
]


def _fake_stacker(sim_type, ea_correction=False):
    """SimulationStacker without __init__ (no snapshot header read)."""
    s = stacker_module.SimulationStacker.__new__(stacker_module.SimulationStacker)
    if sim_type == 'SIMBA':
        s.simType, s.sim, s.feedback, s.snapshot = 'SIMBA', 'm100n1024', 's50', 125
    else:
        s.simType, s.sim, s.feedback, s.snapshot = 'IllustrisTNG', 'TNG300-1', None, 67
    if ea_correction:
        s.ea_correction = True
    s.base_path = '/ROOT/'
    s.nPixels = 100
    s.z = 0.5
    s.header = {'BoxSize': 100000.0, 'HubbleParam': 0.68, 'Omega0': 0.3}
    s.fields, s.maps = {}, {}
    return s


@pytest.fixture
def recorder(monkeypatch):
    """Record every cache path the stacker loads or saves; loads always miss."""
    calls = []

    def fake_load(*a, **k):
        calls.append(('load', str(loadIO._get_data_filepath(*a, **k))))
        raise ValueError('not cached')

    def fake_save(data, *a, **k):
        calls.append(('save', str(loadIO._get_data_filepath(*a, **k))))

    def fake_create(st, pType, nPixels, projection, dim='2D', load=True, base_path=None):
        return np.zeros((nPixels, nPixels) if dim == '2D' else (2, 2, 2))

    monkeypatch.setattr(stacker_module, 'load_data', fake_load)
    monkeypatch.setattr(stacker_module, 'save_data', fake_save)
    monkeypatch.setattr(stacker_module, 'create_field', fake_create)
    return calls


def _requests(s, pType, calls):
    """The load/save requests of the paper's two map products plus a 2D and a 3D field."""
    calls.clear()
    s.makeMap(pType, z=0.5, projection='yz', beamSize=1.6, pixelSize=0.5, save=True, load=True)
    s.makeMap(pType, z=0.5, projection='yz', beamSize=None, pixelSize=0.2, save=True, load=True)
    s.makeField(pType, nPixels=64, projection='xy', save=True, load=True)
    s.makeField(pType, nPixels=32, projection='xy', save=True, load=True, dim='3D')
    return list(calls)


@pytest.mark.parametrize('pType', EA_TYPES + PLAIN_TYPES)
def test_names_flag_off_identical_to_before(recorder, pType):
    for sim_type, template in (('SIMBA', _SIMBA_BEFORE), ('IllustrisTNG', _TNG_BEFORE)):
        got = _requests(_fake_stacker(sim_type), pType, recorder)
        assert got == [(op, path.format(p=pType)) for op, path in template]


@pytest.mark.parametrize('pType', EA_TYPES)
def test_names_flag_on_tagged_for_ea_types(recorder, pType):
    got = _requests(_fake_stacker('SIMBA', ea_correction=True), pType, recorder)
    expected = [(op, path.format(p=pType + '_eacorr')) for op, path in _SIMBA_BEFORE]
    assert got == expected
    as_read = {path.format(p=pType) for _, path in _SIMBA_BEFORE}
    assert not as_read & {path for _, path in got}


@pytest.mark.parametrize('pType', ['total', 'baryon', 'DM', 'Stars'])
def test_names_flag_on_unchanged_for_plain_types(recorder, pType):
    got = _requests(_fake_stacker('SIMBA', ea_correction=True), pType, recorder)
    assert got == [(op, path.format(p=pType)) for op, path in _SIMBA_BEFORE]


def test_masked_3d_cache_names(monkeypatch):
    """create_masked_field's 3D cache read carries the tag too."""
    seen = []

    class Stop(Exception):
        pass

    def fake_load(*a, **k):
        seen.append(str(loadIO._get_data_filepath(*a, **k)))
        raise Stop

    monkeypatch.setattr(mapMaker, 'load_data', fake_load)
    for flag, tag in ((False, ''), (True, '_eacorr')):
        with pytest.raises(Stop):
            mapMaker.create_masked_field(_fake_stacker('SIMBA', flag), 'tau', 32, {},
                                         load3D=True, base_path='/ROOT/')
        assert seen[-1] == f'/ROOT/SIMBA/products/3D/m100n1024_s50_125_tau{tag}_32.npy'


def test_cache_p_type():
    for p in EA_TYPES + ['tau_DM']:
        assert loadIO.cache_p_type(p) == p
        assert loadIO.cache_p_type(p, False) == p
        assert loadIO.cache_p_type(p, True) == p + '_eacorr'
    for p in PLAIN_TYPES + ['BH']:
        assert loadIO.cache_p_type(p, True) == p


def test_in_memory_keys(monkeypatch):
    """stackMap / stackField keys carry the tag only with the flag on, for EA types only."""
    monkeypatch.setattr(stacker_module.SimulationStacker, 'stack_on_array',
                        lambda self, **k: (np.zeros(1), np.ones((1, 1))))
    monkeypatch.setattr(stacker_module.SimulationStacker, 'makeMap',
                        lambda self, *a, **k: np.zeros((2, 2)))
    monkeypatch.setattr(stacker_module.SimulationStacker, 'makeField',
                        lambda self, *a, **k: np.zeros((4, 4)))
    for flag, tag in ((False, ''), (True, '_eacorr')):
        s = _fake_stacker('SIMBA', flag)
        for p in ('ionized_gas', 'total'):
            s.stackMap(p, z=0.5, projection='yz', pixelSize=0.5, beamSize=1.6)
            s.stackField(p, nPixels=4, projection='yz')
        assert set(s.maps) == {('ionized_gas' + tag, 0.5, 'yz', 0.5, 1.6),
                               ('total', 0.5, 'yz', 0.5, 1.6)}
        assert set(s.fields) == {('ionized_gas' + tag, 4, 'yz'), ('total', 4, 'yz')}


def test_flag_rejected_for_non_simba():
    for sim_type in ('IllustrisTNG', 'FLAMINGO'):
        with pytest.raises(ValueError, match='SIMBA only'):
            stacker_module.SimulationStacker('TNG300-1', 67, simType=sim_type,
                                             feedback='L1_m9', ea_correction=True)


def test_class_default_off():
    assert stacker_module.SimulationStacker.ea_correction is False
    assert _fake_stacker('SIMBA').ea_correction is False


def test_zero_h_sum_with_ea_is_capped():
    """EA > 0 over a zero H sum is an infinite ratio, capped at 1 + 2y (as the wrapper does)."""
    ea = np.array([0.5, 1.0], dtype=np.float32)
    zero = np.zeros(2, dtype=np.float32)
    out = mapMaker.simba_electron_abundance(ea, zero, zero)
    np.testing.assert_array_equal(out, np.full(2, NE_CAP, dtype=np.float32))


@pytest.mark.parametrize('ea, hi', [(0.0, 0.0), (np.nan, 0.5), (0.5, np.nan)])
def test_nan_result_raises(ea, hi):
    """0/0 or NaN inputs give NaN, which raises with the count."""
    ea_arr = np.array([0.3, ea], dtype=np.float32)
    hi_arr = np.array([0.5, hi], dtype=np.float32)
    hii_arr = np.array([0.5, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match='1 of 2 particles give NaN'):
        mapMaker.simba_electron_abundance(ea_arr, hi_arr, hii_arr)


@pytest.mark.parametrize('flag', [False, True])
@pytest.mark.parametrize('builder, pType', [('make_mass_field', 'ionized_gas'), ('make_sz_field', 'tau')])
def test_builders_request_species_only_with_flag(monkeypatch, flag, builder, pType):
    """make_mass_field and make_sz_field ask load_subset for the Grackle species iff the flag is on."""
    requested = []
    n = 5

    def fake_load_subset(*a, keys=None, **k):
        requested.append(list(keys))
        data = {'Coordinates': np.full((n, 3), 50.0, dtype=np.float32)}
        for key in keys:
            if key != 'Coordinates':
                data[key] = np.full((n, 3) if key == 'Velocities' else n, 0.5, dtype=np.float32)
        return data

    monkeypatch.setattr(mapMaker, 'load_subset', fake_load_subset)
    monkeypatch.setattr(mapMaker.glob, 'glob', lambda pattern: ['fake_snapshot.hdf5'])
    st = SimpleNamespace(simType='SIMBA', sim='m100n1024', snapshot=125, simPath='/ROOT/',
                         nPixels=4, z=0.5, ea_correction=flag,
                         header={'BoxSize': 100.0, 'HubbleParam': 0.68},
                         snapPath=lambda *a, **k: 'fake_snapshot.hdf5')
    field = getattr(mapMaker, builder)(st, pType, nPixels=4, projection='yz')
    assert field.shape == (4, 4) and np.all(np.isfinite(field))
    assert len(requested) == 1
    has_species = {'GrackleHI', 'GrackleHII'} <= set(requested[0])
    assert has_species == flag
    assert 'ElectronAbundance' in requested[0]
