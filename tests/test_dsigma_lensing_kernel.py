"""Tests for the v2 filter (``DSigma_lensing``) in the map-level estimator.

The cross-correlation programme computes filtered amplitudes by correlating
maps with a pixelized kernel (``rprofiles.compute_Y_matrix``) or as Parseval
sums (``make_ck_spectra.py``).  The v2 filter enters both as one more linear
kernel, the lensing-bin average of DeltaSigma.  Four things have to hold, and
a mistake in any of them would give plausible numbers:

1. **The analytic transform** ``kernels.w_dsigma_lensing`` is the bin average
   of ``J2(kR)``, through its small-``k`` series and its closed form.
2. **The pixel kernel** ``rprofiles.build_lensing_kernel`` is
   ``filters.delta_sigma_lensing_weights`` at zero offset, compensated, with
   the continuum value at its centre and the analytic transform at low ``k``.
3. **The amplitudes**: ``compute_Y_matrix`` with ``lensing_edges`` equals a
   direct stack of the weights on the galaxies' pixels and the Parseval sum,
   and leaves the v1 amplitudes untouched.
4. **The wiring**: the edges are the stacker's, the option is off by default,
   the grid guard refuses a grid that would move the bins, and the regression
   check matches apertures by value.

Run with::

    cd tests/
    pytest test_dsigma_lensing_kernel.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.fft
from scipy.special import jv

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts' / 'cross_corr'))

import kernels as kn  # noqa: E402
import rprofiles as rp  # noqa: E402
import make_calibration_factor as mcf  # noqa: E402
import make_ck_spectra as mck  # noqa: E402
import round3a_lib as lib  # noqa: E402
from filters import delta_sigma_lensing_weights  # noqa: E402

DATA_RADII = np.linspace(1.0, 6.0, 9)


def quadrature_transform(k, a, b, n=400):
    """Bin average of J2(kR) over [a, b] by Gauss-Legendre quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    R = 0.5 * (b - a) * nodes + 0.5 * (b + a)
    w = 0.5 * (b - a) * weights
    return 2.0 * (jv(2, np.outer(k, R)) * R) @ w / (b ** 2 - a ** 2)


def random_fields(n=96, n_gal=400, seed=3):
    """Two smooth overdensity maps and an NGP galaxy count map."""
    rng = np.random.default_rng(seed)
    kx = np.fft.fftfreq(n)[:, None]
    ky = np.fft.rfftfreq(n)[None, :]
    damp = np.exp(-(kx ** 2 + ky ** 2) / (2 * 0.08 ** 2))
    fields = {}
    for key in ('b', 'm'):
        white = rng.normal(size=(n, n))
        smooth = scipy.fft.irfft2(scipy.fft.rfft2(white) * damp, s=(n, n))
        fields[key] = smooth - smooth.mean()
    rows, cols = rng.integers(0, n, n_gal), rng.integers(0, n, n_gal)
    counts = np.zeros((n, n))
    np.add.at(counts, (rows, cols), 1.0)
    return fields, counts, rows, cols


class TestAnalyticTransform:
    """``kernels.w_dsigma_lensing`` against the bin average of J2."""

    @pytest.mark.parametrize('a,b', [(0.7406, 1.3503), (2.5888, 3.1929),
                                     (5.6789, 6.3392)])
    def test_matches_quadrature_across_the_series_switch(self, a, b):
        k = np.concatenate([np.geomspace(1e-6, 0.5 / b, 40),
                            np.linspace(0.5 / b, 12.0, 400)])
        got = kn.w_dsigma_lensing(k, a, b)
        assert np.allclose(got, quadrature_transform(k, a, b),
                           rtol=1e-9, atol=1e-13)

    def test_is_compensated_with_the_stated_low_k_limit(self):
        a, b = 0.7406, 1.3503
        k = np.array([1e-5, 1e-4, 1e-3])
        got = kn.w_dsigma_lensing(k, a, b)
        assert np.allclose(got, k ** 2 * (a ** 2 + b ** 2) / 16.0, rtol=1e-5)

    def test_narrow_bin_is_the_local_delta_sigma_kernel(self):
        k = np.linspace(0.05, 8.0, 200)
        got = kn.w_dsigma_lensing(k, 2.0 - 1e-4, 2.0 + 1e-4)
        assert np.allclose(got, jv(2, 2.0 * k), atol=1e-6)

    def test_rejects_inverted_edges(self):
        with pytest.raises(ValueError):
            kn.w_dsigma_lensing(np.array([1.0]), 2.0, 1.0)


class TestPixelKernel:
    """``rprofiles.build_lensing_kernel``."""

    N, PIX, A, B = 256, 0.1, 0.7406, 1.3503

    def kernel(self):
        return rp.build_lensing_kernel(self.N, self.PIX, self.A, self.B)

    def test_is_the_stacker_weights_at_zero_offset(self):
        kern = self.kernel()
        half = int(np.ceil(self.B / self.PIX))
        stamp = delta_sigma_lensing_weights(half, self.PIX,
                                            np.array([self.A, self.B]))[0]
        idx = np.arange(-half, half + 1) % self.N
        assert np.array_equal(kern[np.ix_(idx, idx)], stamp)
        # Nothing outside the stamp.
        assert np.isclose(np.abs(kern).sum(), np.abs(stamp).sum(), rtol=1e-14)

    def test_is_compensated(self):
        # Measured: 4e-13 of the largest weight.
        kern = self.kernel()
        assert abs(kern.sum()) < 1e-11 * np.abs(kern).max()

    def test_centre_value_is_the_continuum_one(self):
        # The central pixel lies wholly inside the inner edge, where the
        # continuous kernel is 2 ln(b/a) / (pi (b^2 - a^2)).
        expected = 2.0 * np.log(self.B / self.A) / (
            np.pi * (self.B ** 2 - self.A ** 2))
        assert np.isclose(self.kernel()[0, 0], expected, rtol=1e-12)

    def test_transform_matches_the_analytic_one_at_low_k(self):
        # The weights are the pixel average of the continuous kernel, so their
        # DFT is the analytic transform times the pixel window, up to the
        # aliasing of the kernel's two edges.  Measured: 1.7e-3 of the peak.
        kern = self.kernel()
        spec = np.real(scipy.fft.rfft2(kern)) * self.PIX ** 2
        kx = 2 * np.pi * np.fft.fftfreq(self.N, d=self.PIX)[:, None]
        ky = 2 * np.pi * np.fft.rfftfreq(self.N, d=self.PIX)[None, :]
        kk = np.hypot(kx, ky)
        window = np.sinc(kx * self.PIX / (2 * np.pi)) * np.sinc(
            ky * self.PIX / (2 * np.pi))
        sel = (kk > 0) & (kk < 6.0)
        expected = kn.w_dsigma_lensing(kk[sel], self.A, self.B) * window[sel]
        assert np.max(np.abs(spec[sel] - expected)) < 5e-3 * np.abs(
            expected).max()

    def test_rejects_a_kernel_larger_than_the_box(self):
        with pytest.raises(ValueError):
            rp.build_lensing_kernel(16, 0.2, 1.0, 5.0)
        with pytest.raises(ValueError):
            rp.build_lensing_kernel(64, 0.2, 2.0, 1.0)


class TestAmplitudes:
    """``compute_Y_matrix`` with the lensing filter."""

    PIX = 0.25
    RADII = np.array([1.0, 1.625, 2.25, 2.875])

    def setup_method(self):
        fields, counts, self.rows, self.cols = random_fields()
        self.n = counts.shape[0]
        self.deltas = dict(fields)
        self.deltas['g'] = rp.to_overdensity(counts)
        self.nbar = counts.sum() / counts.size
        self.edges = rp.lensing_bin_edges(self.RADII)

    def run(self, lensing=True):
        return rp.compute_Y_matrix(
            self.deltas, self.PIX, radii=self.RADII, nbar_pix=self.nbar,
            lensing_edges=self.edges if lensing else None)

    def test_galaxy_cross_is_the_stack_on_the_galaxy_pixels(self):
        Y = self.run()['Y'][rp.LENSING_FILTER]
        for key in ('b', 'm'):
            for i in range(len(self.RADII)):
                kern = rp.build_lensing_kernel(self.n, self.PIX,
                                               self.edges[i], self.edges[i + 1])
                filt = rp.filtered_map(self.deltas[key],
                                       rp.kernel_spectrum(kern),
                                       (self.n, self.n))
                stack = filt[self.rows, self.cols].mean()
                assert np.isclose(Y[rp._pair_key('g', key)][i], stack,
                                  rtol=1e-9, atol=1e-14)

    def test_stack_route_matches_a_direct_cutout_sum(self):
        # The filtered map at a pixel is the weights times the periodic cutout.
        i = 1
        half = int(np.ceil(self.edges[i + 1] / self.PIX))
        stamp = delta_sigma_lensing_weights(
            half, self.PIX, self.edges[i:i + 2])[0]
        off = np.arange(-half, half + 1)
        direct = np.mean([
            np.sum(stamp * self.deltas['b'][np.ix_((r + off) % self.n,
                                                   (c + off) % self.n)])
            for r, c in zip(self.rows, self.cols)])
        got = self.run()['Y'][rp.LENSING_FILTER][rp._pair_key('g', 'b')][i]
        assert np.isclose(got, direct, rtol=1e-9, atol=1e-14)

    def test_matches_the_parseval_sum(self):
        out = self.run()
        binning = lib.ModeBinning(self.n, self.PIX, 0.5)
        Fb = scipy.fft.rfft2(self.deltas['b'])
        Fm = scipy.fft.rfft2(self.deltas['m'])
        weighted = binning.weighted(np.real(Fb * np.conj(Fm)))
        kernels = [k for k in mck.kernel_list(
            self.n, self.PIX, self.RADII, 0.75, np.array([]), [],
            lensing_edges=self.edges) if k[0] == rp.LENSING_FILTER]
        assert [k[1] for k in kernels] == list(range(len(self.RADII)))
        for _, i, spec, k0 in kernels:
            exact = lib.exact_amplitude(spec, weighted, self.n)
            got = out['Y'][rp.LENSING_FILTER][rp._pair_key('b', 'm')][i]
            assert np.isclose(exact, got, rtol=1e-9, atol=1e-14)
            kern = rp.build_lensing_kernel(self.n, self.PIX, self.edges[i],
                                           self.edges[i + 1])
            assert k0 == kern[0, 0]

    def test_v1_amplitudes_are_untouched_and_off_by_default(self):
        with_l, without = self.run(True), self.run(False)
        assert rp.LENSING_FILTER not in without['Y']
        for filt in ('Sigma', 'DSigma', 'Upsilon'):
            for pair, values in without['Y'][filt].items():
                assert np.array_equal(values, with_l['Y'][filt][pair])
                assert np.array_equal(without['Y_jk'][filt][pair],
                                      with_l['Y_jk'][filt][pair])

    def test_jackknife_shape_and_edge_count_guard(self):
        out = self.run()
        jk = out['Y_jk'][rp.LENSING_FILTER][rp._pair_key('b', 'm')]
        assert jk.shape == (out['n_jk'], len(self.RADII))
        with pytest.raises(ValueError):
            rp.compute_Y_matrix(self.deltas, self.PIX, radii=self.RADII,
                                nbar_pix=self.nbar,
                                lensing_edges=self.edges[:-1])


class TestWiring:
    """Edges, the config option and the regression check."""

    def test_edges_need_three_radii(self):
        with pytest.raises(ValueError, match='>= 3 radii'):
            rp.lensing_bin_edges(np.array([1.0, 2.0]))

    def test_edges_are_the_data_bins(self):
        edges = rp.lensing_bin_edges(DATA_RADII)
        assert edges.shape == (10,)
        assert np.allclose(np.sqrt(edges[:-1] * edges[1:]), DATA_RADII,
                           rtol=1e-12)
        # The first edge of the data's bins (stack_on_array's lensEdge0 note).
        assert round(float(edges[0]), 4) == 0.7406

    def test_option_is_off_by_default_and_guards_the_grid(self):
        base = {'min_radius': 1.0, 'max_radius': 6.0, 'num_radii': 9}
        assert mcf.lensing_edges_for(base, DATA_RADII) is None
        on = dict(base, lensing_filter=True)
        assert np.allclose(mcf.lensing_edges_for(on, DATA_RADII),
                           rp.lensing_bin_edges(DATA_RADII))
        extended = np.append(DATA_RADII, 6.625)
        with pytest.raises(ValueError):
            mcf.lensing_edges_for(on, extended)

    def test_build_filters_carries_the_lensing_filter(self):
        fields, counts, _, _ = random_fields()
        deltas = dict(fields)
        deltas['e'] = 0.5 * fields['b'] + 0.1 * fields['m']
        deltas['g'] = rp.to_overdensity(counts)
        radii = np.array([1.0, 1.625, 2.25, 2.875])
        Ymat = rp.compute_Y_matrix(
            deltas, 0.25, radii=radii, nbar_pix=counts.sum() / counts.size,
            lensing_edges=rp.lensing_bin_edges(radii))
        filters = mcf.build_filters(Ymat, radii, [1.0], [], 0.16)
        assert rp.LENSING_FILTER in filters
        entry = filters[rp.LENSING_FILTER]
        assert entry['mask'].all()
        # Convention T recombination, on the lensing amplitudes.
        Y = entry['Y']
        assert np.allclose(Y[mcf._pair('g', 't')],
                           0.84 * Y[mcf._pair('g', 'm')]
                           + 0.16 * Y[mcf._pair('b', 'g')])

    def test_regression_matches_apertures_by_value(self, tmp_path):
        radii = np.array([1.0, 2.25, 6.0])
        ref_radii = np.array([1.0, 1.625, 2.0, 2.25, 6.0])
        rng = np.random.default_rng(0)
        ref = {'radii': ref_radii, 'meta_n_galaxies': np.array(10),
               'meta_nbar_pix': np.array(0.01)}
        filters = {}
        for filt in ('Sigma', 'DSigma'):
            full = rng.normal(size=ref_radii.size) + 3.0
            ref[f'Y_bm_{filt}'] = full
            filters[filt] = {'Y': {('b', 'm'): full[[0, 3, 4]].copy()}}
        np.savez(tmp_path / 'calibration_run_67_yz.npz', **ref)

        args = (tmp_path, 'run', 67, 'yz', radii, filters, 10, 0.01)
        assert mcf.regression_against_reference(*args, verbose=False)['reg_pass']

        filters['DSigma']['Y'][('b', 'm')][1] *= 1.0 + 1e-6
        assert not mcf.regression_against_reference(
            *args, verbose=False)['reg_pass']
        filters['DSigma']['Y'][('b', 'm')][1] /= 1.0 + 1e-6
        assert mcf.regression_against_reference(*args, verbose=False)['reg_pass']

        # A NaN must fail, not be skipped.
        kept = filters['Sigma']['Y'][('b', 'm')][0]
        filters['Sigma']['Y'][('b', 'm')][0] = np.nan
        assert not mcf.regression_against_reference(
            *args, verbose=False)['reg_pass']
        filters['Sigma']['Y'][('b', 'm')][0] = kept

        # A different sample, an aperture off the reference grid, a missing file.
        assert not mcf.regression_against_reference(
            tmp_path, 'run', 67, 'yz', radii, filters, 11, 0.01,
            verbose=False)['reg_pass']
        assert not mcf.regression_against_reference(
            tmp_path, 'run', 67, 'yz', np.array([1.0, 2.3, 6.0]), filters,
            10, 0.01, verbose=False)['reg_pass']
        assert not mcf.regression_against_reference(
            tmp_path, 'other', 67, 'yz', radii, filters, 10, 0.01,
            verbose=False)['reg_pass']
