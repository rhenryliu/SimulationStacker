# The v2 filter (`DSigma_lensing`) in the cross-correlation programme: record

**Written 2026-12-08, append-only.** Scored against `predictions/2026-12-08_dsigma_lensing.md` (written before the run); the choices are in `decisions.md` D-24. Every number below comes from `data/cross_corr_C/dsigma_lensing/dsigma_lensing_analysis.txt` (the analysis output) unless another source is named. Baryons and Convention T unless stated. "v1" is the v1 filter (`DSigma`), recomputed from the committed products at the same nine apertures; it is quoted here for the comparison only.

## Summary

- **The calibration factor keeps its size and its spread across runs.** At $z\approx0.5$, $C(1')$ = 1.121–1.164 (v1: 1.106–1.167) and $C(6')$ = 0.994–1.031 (v1: 0.993–1.028). The four-run scatter is 4.7 per cent (v1: 4.5 on the same bins). The pass criterion of Gate A (10 per cent) is met at every slice; the largest value is 8.1 per cent at $z\approx0.26/0.30$ (v1: 5.9).
- **The two codes agree less well.** TNG300-1 and FLAMINGO fiducial differ by 4.1 per cent at $z\approx0.5$ (v1: 1.3) and by 13.0 per cent at $z\approx0.26/0.30$ (v1: 9.3), both at $1'$ (Convention C, the records' measure). At $z\approx0.75$ and $1.0$ they agree to 1.1 and 1.0 per cent.
- **The v2 filter probes smaller scales at a given aperture.** At $1'$, $z\approx0.5$, its response range is 2.11–9.14 $h\,{\rm Mpc}^{-1}$ with $k_{50}$ = 5.65 (v1: 1.80–7.37, 4.66). The difference shrinks to 5 per cent in $k_{50}$ at $6'$.
- **The window term is still nearly feedback-blind and the mediation term still carries the ordering.** At $1'$, $z\approx0.5$: $W$ = 1.044–1.057, $M$ = 1.061–1.115, ordered fiducial < Jet < fgas−8σ.
- **The electron-to-baryon step is larger at small apertures.** $Y_{bm}/Y_{em}$ at $1'$ is 1.22–2.16 at $z\approx0.5$ (v1: 1.16–1.85) and 1.50–3.21 at $z\approx0.26/0.30$ (v1: 1.35–2.63); at $6'$ it is unchanged (1.03–1.11 and 1.04–1.17).
- **The weighting acts as before, and the filter does not explain the tension with the data.** Under $M_*^{2/3}$, $C_{\mathcal F}(1')$ falls in 8 of 8 cells through $M_{\mathcal F}$. The simulated $f_{\rm gas}$ shift at $1'$, $z\approx0.5$, is 1.057–1.090 (v1: 1.070–1.083), still above 1, against 0.951 ± 0.018 in the data (LRG bins combined, DESIxHSC-Lensing `docs/lensing_mstarweight.md`).
- **Two of eighteen scored items failed** (§4): the rise of $C(1')$ was not uniform (TNG300-1 +0.051, fgas−8σ −0.012), and the spread of $W(1')$ across the FLAMINGO variants is 0.0104 against a threshold of 0.01.

## 1. What was run

| item | value |
|---|---|
| filter | the v2 filter (`DSigma_lensing`): the lensing-bin average of $\Delta\Sigma$ over bins whose geometric means are the nine apertures $1'$–$6'$; edges 0.7406, 1.3503, 1.9556, 2.5888, 3.1929, 3.8367, 4.4350, 5.0874, 5.6789, 6.3392 arcmin. No beam, no stamps (D-24) |
| code | `src/rprofiles.py` (`build_lensing_kernel`, `lensing_bin_edges`, `compute_Y_matrix(lensing_edges=...)`), `src/kernels.py` (`w_dsigma_lensing`); `make_calibration_factor.py` and `make_ck_spectra.py` with `stack.lensing_filter` (new, off by default), a regression check against the committed v1 products, and `save_filters` |
| configs | `scripts/configs/cross_corr/dsigma_lensing/z026.yaml`, `z05.yaml` (both scripts), `z075.yaml`, `z10.yaml` (calibration only). Samples, snapshots, grids and jackknife as `calibration_z*.yaml`; weighted samples as `mstar_weighted_z*.yaml` |
| runner | `scripts/cross_corr/runINT_dsigma_lensing.sh` |
| job | 62896122, interactive QOS, 1 CPU node, 52 min 26 s, peak 112.9 GB (`seff`); TNG300-1 $z\approx0.5$ first as the smoke test (1.9 min for both scripts) |
| log | `/pscratch/sd/r/rhliu/logs/dsigma_lensing_xcorr-20261208-132308.log` |
| outputs | `data/cross_corr_C/dsigma_lensing/calibration_<run>_<snap>_yz.npz` (16 files) and `ck_spectra_<run>_<snap>_yz.npz` (8 files); they hold the v2 filter only |
| analysis | `scripts/cross_corr/dsigma_lensing_analysis.py` (login node); `data/cross_corr_C/dsigma_lensing/dsigma_lensing_analysis.{txt,npz}` |
| figures | `scripts/cross_corr/plot_paper_outline.py`; `docs/cross_corr/paper_outline/img/` and `figures/2026-12/12-08/paper_outline/` (git-ignored) |
| tests | `tests/test_dsigma_lensing_kernel.py` (21, new); the existing `test_rprofiles`, `test_kernels`, `test_calibration_factor`, `test_round3a`, `test_mstar_weighted`, `test_delta_sigma_lensing` (207): all pass |

## 2. Acceptance checks

| # | check | result |
|---|---|---|
| 1 | The pixel kernel sums to zero and equals `filters.delta_sigma_lensing_weights` at zero offset | **pass**: sum $4\times10^{-13}$ of the largest weight; identical arrays (unit tests) |
| 2 | FFT of the pixel kernel against the analytic transform | **pass**: within $1.7\times10^{-3}$ of the peak for $k<6\,{\rm arcmin}^{-1}$ at $0.1'$ pixels, once the pixel window is included; the analytic transform matches a quadrature of $J_2$ to $10^{-9}$ |
| 3 | The v1 amplitudes computed in the same pass against the committed products | **pass**, all 24 files: relative difference 0 (calibration) and at most $1.5\times10^{-12}$ (spectra); sample size and $\bar n_{\rm pix}$ identical. With the option off the outputs were not regenerated; the unit tests check that the v1 arrays are unchanged by the option |
| 4 | $C_{\mathcal F}=W_{\mathcal F}M_{\mathcal F}$, and the map-level $C$ against the exact Parseval $C$ | **pass**: $2.2\times10^{-16}$ and $7.2\times10^{-13}$ |
| 5 | Map-level $Y_{gt}/Y_{gb}$ and $Y_{gb}/Y_{ge}$ against `stack_on_array` on the same maps and galaxies (TNG300-1, $z\approx0.5$) | **pass**: the ratios differ by at most 0.18 per cent, against a jackknife error of 0.33–0.62 per cent on $C$; the worst case is 0.34 of that error. The amplitudes themselves differ by up to 0.8 per cent at $1'$, the same way for all three fields (`figures/2026-12/12-08/dsigma_lensing/centring_check.txt`, from `scratch/dsigma_lensing_centring_check.py`, git-ignored) |
| 6 | Unit tests | **pass** (228) |

For information, from the same check: the 0.25′ stamps of the production filter change $Y_{gt}/Y_{gb}$ by at most 0.19 per cent and $Y_{gb}/Y_{ge}$ by +0.8 per cent at $1'$ on these unbeamed maps (0.3 per cent or less from $1.6'$).

## 3. Results

### 3.1 The calibration factor

$C^{\rm T}_b$ with its 16-region jackknife error, and the v1 value at the same aperture:

| slice | run | $C(1')$ | v1 | $C(6')$ | v1 | $C^{\rm T}_e(1')$ | v1 |
|---|---|---|---|---|---|---|---|
| $z\approx0.26/0.30$ | TNG300-1 | 1.254 ± 0.008 | 1.245 | 1.021 ± 0.004 | 1.015 | 1.636 | 1.462 |
| | FLAMINGO fiducial | 1.105 ± 0.001 | 1.137 | 1.026 ± 0.001 | 1.023 | 1.576 | 1.461 |
| | FLAMINGO Jet | 1.082 ± 0.001 | 1.114 | 1.073 ± 0.002 | 1.069 | 1.576 | 1.463 |
| | FLAMINGO fgas−8σ | 1.066 ± 0.001 | 1.109 | 1.095 ± 0.002 | 1.087 | 1.705 | 1.615 |
| $z\approx0.5$ | TNG300-1 | 1.164 ± 0.006 | 1.113 | 1.002 ± 0.006 | 1.001 | 1.260 | 1.158 |
| | FLAMINGO fiducial | 1.121 ± 0.001 | 1.106 | 0.994 ± 0.001 | 0.993 | 1.302 | 1.204 |
| | FLAMINGO Jet | 1.148 ± 0.002 | 1.141 | 1.031 ± 0.002 | 1.028 | 1.383 | 1.283 |
| | FLAMINGO fgas−8σ | 1.155 ± 0.001 | 1.167 | 1.028 ± 0.002 | 1.022 | 1.569 | 1.447 |
| $z\approx0.75$ | TNG300-1 | 1.096 ± 0.004 | 1.062 | 0.996 ± 0.006 | 1.001 | 1.139 | 1.081 |
| | FLAMINGO fiducial | 1.101 ± 0.001 | 1.075 | 0.995 ± 0.002 | 0.996 | 1.188 | 1.116 |
| | FLAMINGO Jet | 1.132 ± 0.001 | 1.117 | 1.012 ± 0.002 | 1.008 | 1.254 | 1.187 |
| | FLAMINGO fgas−8σ | 1.178 ± 0.002 | 1.169 | 1.004 ± 0.001 | 1.001 | 1.441 | 1.331 |
| $z\approx1.0$ | TNG300-1 | 1.074 ± 0.004 | 1.048 | 1.003 ± 0.008 | 1.007 | 1.102 | 1.062 |
| | FLAMINGO fiducial | 1.082 ± 0.001 | 1.056 | 0.999 ± 0.002 | 0.998 | 1.135 | 1.078 |
| | FLAMINGO Jet | 1.122 ± 0.001 | 1.105 | 1.002 ± 0.003 | 0.999 | 1.203 | 1.152 |
| | FLAMINGO fgas−8σ | 1.183 ± 0.002 | 1.158 | 0.998 ± 0.002 | 0.996 | 1.366 | 1.265 |

- Convention T and Convention C differ by at most 0.0077 over $1'$–$6'$ (at $z\approx0.26/0.30$; 0.0036 or less at the other slices).
- The filtered $x^{\rm T}_{\mathcal F}$ itself is 0.48–0.70 at $1'$ and 0.81–0.97 at $6'$ across the four runs at $z\approx0.5$ (keys `cal__z05__<run>__x_t_b` of the analysis npz).
- At $z\approx0.26/0.30$ the FLAMINGO curves are not monotonic in aperture: they peak near $1.6'$–$3'$ and are lower at $1'$ (F1 of the outline), and the strong-feedback runs are still at 1.07–1.10 at $6'$. The ordering of the FLAMINGO variants at $1'$ is reversed there (fiducial highest), as it was under v1.

### 3.2 Scatter across runs

Standard deviation over the runs (ddof 1) over their mean, maximum over the nine apertures; Convention C, as the round-two record. "Code difference" is $|C_{\rm TNG}-C_{\rm fid}|$ over their mean, maximum over the apertures, the records' "cross-code agreement" ($\sqrt2$ times the two-run scatter).

| slice | gas | four runs | v1 | code difference | v1 | mean of $\lvert C-1\rvert$ | v1 |
|---|---|---|---|---|---|---|---|
| $z\approx0.26/0.30$ | $b$ | 0.081 | 0.059 | 0.130 | 0.093 | 0.105 | 0.101 |
| | $e$ | 0.071 | 0.070 | 0.042 | 0.037 | 0.217 | 0.184 |
| $z\approx0.5$ | $b$ | 0.047 | 0.045 | 0.041 | 0.013 | 0.062 | 0.054 |
| | $e$ | 0.094 | 0.095 | 0.030 | 0.032 | 0.102 | 0.080 |
| $z\approx0.75$ | $b$ | 0.046 | 0.043 | 0.011 | 0.012 | 0.042 | 0.034 |
| | $e$ | 0.101 | 0.090 | 0.036 | 0.027 | 0.063 | 0.047 |
| $z\approx1.0$ | $b$ | 0.044 | 0.047 | 0.010 | 0.010 | 0.030 | 0.023 |
| | $e$ | 0.095 | 0.079 | 0.025 | 0.012 | 0.046 | 0.034 |

Aperture by aperture (keys `cal__<slice>__<run>__C_b` of the analysis npz), the code difference at $z\approx0.5$ is 4.1 per cent at $1'$ and at most 1.2 per cent from $1.6'$ outwards; at $z\approx0.26/0.30$ it is 13.0 per cent at $1'$, 5.2 at $1.6'$ and at most 1.7 beyond; at $z\approx0.75$ and $1.0$ it is at most 1.1 and 1.0 per cent at any aperture.

The v1 column on the record's own twelve bins gives 0.047 and 0.059 for the four-run scatter at the two lower slices and 0.013 for the code difference at $z\approx0.5$, the numbers of `tasks_7_to_10_record.md` (checked 2026-12-08 from the committed files).

### 3.3 Response ranges and $C(k)$

$k_{05}$ / $k_{50}$ / $k_{95}$ in $h\,{\rm Mpc}^{-1}$ against FLAMINGO fiducial's $P_{mm}$:

| aperture | $z\approx0.5$ | v1 | $z\approx0.26/0.30$ | v1 |
|---|---|---|---|---|
| $1'$ | 2.11 / 5.65 / 9.14 | 1.80 / 4.66 / 7.37 | 3.00 / 8.68 / 14.45 | 2.51 / 7.12 / 11.65 |
| $2.25'$ | 1.17 / 2.84 / 4.25 | 1.07 / 2.53 / 3.72 | 1.69 / 4.32 / 6.63 | 1.52 / 3.83 / 5.80 |
| $3.5'$ | 0.81 / 1.90 / 2.73 | 0.76 / 1.75 / 2.47 | 1.19 / 2.92 / 4.32 | 1.11 / 2.68 / 3.91 |
| $6'$ | 0.44 / 1.12 / 1.59 | 0.44 / 1.07 / 1.48 | 0.78 / 1.77 / 2.51 | 0.70 / 1.69 / 2.35 |

$C(k)$ itself does not depend on the filter. Over the v2 filter's $1'$ range it is 1.042–1.148 at $z\approx0.5$ (fiducial sample, Convention C; per run: TNG300-1 1.052–1.148, fiducial 1.042–1.050, Jet 1.063–1.093, fgas−8σ 1.062–1.118) and 0.977–1.166 at $z\approx0.26/0.30$, where the three FLAMINGO runs dip below 1 at the high-$k$ end of the range.

### 3.4 The split $C_{\mathcal F}=W_{\mathcal F}M_{\mathcal F}$

At $1'$ ($C$, $W$, $M$; v1 in brackets), Convention T:

| slice | run | v2 | v1 |
|---|---|---|---|
| $z\approx0.5$ | TNG300-1 | 1.164, 1.044, 1.115 | [1.113, 1.026, 1.085] |
| | FLAMINGO fiducial | 1.121, 1.057, 1.061 | [1.106, 1.049, 1.055] |
| | FLAMINGO Jet | 1.148, 1.055, 1.088 | [1.141, 1.051, 1.085] |
| | FLAMINGO fgas−8σ | 1.155, 1.046, 1.104 | [1.167, 1.054, 1.108] |
| $z\approx0.26/0.30$ | TNG300-1 | 1.254, 1.079, 1.162 | [1.245, 1.072, 1.162] |
| | FLAMINGO fiducial | 1.105, 1.052, 1.050 | [1.137, 1.064, 1.069] |
| | FLAMINGO Jet | 1.082, 1.048, 1.032 | [1.114, 1.063, 1.048] |
| | FLAMINGO fgas−8σ | 1.066, 1.026, 1.039 | [1.109, 1.048, 1.059] |

- Convention C at $z\approx0.5$: $W$ = 1.048–1.060, $M$ = 1.057–1.114. The v1 values recomputed here are the Round 3A table's (1.114/1.028/1.084, 1.105/1.051/1.051, 1.138/1.053/1.081, 1.166/1.056/1.104).
- The spread of $W(1')$ across the three FLAMINGO variants is 0.0104 at $z\approx0.5$ and 0.0265 at $z\approx0.26/0.30$ (Convention T).
- At $6'$, $z\approx0.5$: $W$ = 0.983–0.992 and $M$ = 1.005–1.045, so $C\to1$ in the strong-feedback runs is again partly a cancellation.

### 3.5 Uncorrected recovery and window residual

Nine apertures, Convention C, as `plot_task9.report_metrics`:

| slice | mean of $1/C$ | v1, same bins | window residual | v1, same bins |
|---|---|---|---|---|
| $z\approx0.5$ | 0.914–0.971 | 0.920–0.978 | +0.6 to +1.4 per cent | +0.5 to +1.5 |
| $z\approx0.26/0.30$ | 0.886–0.923 | 0.884–0.927 | +0.8 to +1.2 per cent | +0.7 to +1.3 |

The round-two record quotes 0.92–0.98 and +0.8 to +1.7 per cent for v1 on its twelve bins and its own spectra binning; the recovery is reproduced here, the residual to about 0.3 per cent.

### 3.6 Electrons to baryons

Matter-crossed $Y_{bm}/Y_{em}$ with its jackknife error, the total-matter version $Y_{bt}/Y_{et}$ and the galaxy-crossed $Y_{gb}/Y_{ge}$:

| slice | run | $Y_{bm}/Y_{em}$, $1'$ | v1 | $6'$ | v1 | $Y_{bt}/Y_{et}$, $1'$ | $Y_{gb}/Y_{ge}$, $1'$ | v1 |
|---|---|---|---|---|---|---|---|---|
| $z\approx0.26/0.30$ | TNG300-1 | 1.503 ± 0.007 | 1.354 | 1.041 | 1.039 | 1.486 | 1.939 | 1.577 |
| | FLAMINGO fiducial | 2.325 ± 0.004 | 1.932 | 1.105 | 1.099 | 2.296 | 3.275 | 2.453 |
| | FLAMINGO Jet | 2.520 ± 0.004 | 2.079 | 1.127 | 1.120 | 2.487 | 3.624 | 2.697 |
| | FLAMINGO fgas−8σ | 3.210 ± 0.005 | 2.635 | 1.173 | 1.161 | 3.159 | 5.051 | 3.776 |
| $z\approx0.5$ | TNG300-1 | 1.223 ± 0.003 | 1.162 | 1.032 | 1.031 | 1.217 | 1.318 | 1.206 |
| | FLAMINGO fiducial | 1.693 ± 0.002 | 1.492 | 1.075 | 1.072 | 1.677 | 1.948 | 1.611 |
| | FLAMINGO Jet | 1.785 ± 0.002 | 1.566 | 1.088 | 1.083 | 1.768 | 2.130 | 1.748 |
| | FLAMINGO fgas−8σ | 2.162 ± 0.002 | 1.854 | 1.106 | 1.100 | 2.130 | 2.895 | 2.269 |

At $z\approx0.75$ and $1.0$ the matter-crossed step at $1'$ is 1.15–1.71 and 1.12–1.51 (v1: 1.11–1.53 and 1.10–1.39), and 1.03–1.09 at $6'$ at both. The total-matter version is within 2 per cent of the matter-crossed one everywhere.

### 3.7 Weighted samples

Convention C. "Cells" are the four runs at the two slices, fiducial samples (LRG-like at $z\approx0.5$, BGS-like at $z\approx0.26/0.30$).

| quantity | unweighted | $M_*^{2/3}$ | with the floor | v1, $M_*^{2/3}$ |
|---|---|---|---|---|
| median $r^{\rm raw}_{gm}$ over the $1'$ range, $z\approx0.5$ | 0.673–0.696 | 0.775–0.791 | 0.750–0.768 | |
| the same, $z\approx0.26/0.30$ | 0.662–0.698 | 0.801–0.826 | 0.766–0.800 | |
| $C_{\mathcal F}(1')$, $z\approx0.5$ | 1.120–1.167 | 1.064–1.120 | 1.083–1.131 | 1.105–1.166 → 1.046–1.124 |
| $C_{\mathcal F}(1')$, $z\approx0.26/0.30$ | 1.059–1.257 | 1.044–1.141 | 1.049–1.175 | 1.105–1.249 → 1.076–1.129 |
| FLAMINGO spread of $C_{\mathcal F}(1')$, $z\approx0.5$ | 0.032 | 0.056 | 0.048 | |
| the same, $z\approx0.26/0.30$ | 0.045 | 0.021 | 0.021 | |

- $C_{\mathcal F}(1')$ falls in 8 of 8 cells under $M_*^{2/3}$; $W_{\mathcal F}(1')$ changes by at most 0.0042.
- **Gains and the $f_{\rm gas}$-like shift** (weighted over unweighted, $M_*^{2/3}$, fiducial samples; v1 in brackets):

  | slice | kSZ-like gain, $1'$ | lensing-like gain, $1'$ | shift, $1'$ | shift, $6'$ | shift, mean over $1'$–$6'$ |
  |---|---|---|---|---|---|
  | $z\approx0.5$ | 1.329–1.375 [1.353–1.384] | 1.257–1.272 [1.264–1.281] | 1.057–1.090 [1.070–1.083] | 1.002–1.027 [1.002–1.026] | 1.028–1.058 |
  | $z\approx0.26/0.30$ | 1.377–1.556 [1.417–1.554] | 1.334–1.344 [1.347–1.357] | 1.033–1.158 [1.052–1.146] | 1.024–1.064 [1.018–1.060] | 1.075–1.081 |

  With the floor the shift at $1'$ is 1.037–1.058 and 1.022–1.108. The v1 ranges of the alternative-density samples reproduce the table of DESIxHSC-Lensing `docs/lensing_mstarweight.md` §4 (1.051–1.089 and the others), whose bands combine both densities.
- **Against the data** (`paper_outline_figures.txt`, F7; bands over the four runs and both densities): for LRG bin 1 the simulated band of the shift is 1.033–1.092 at $1'$ and its mean over $1'$–$6'$ is 1.042, against a measured 0.990 ± 0.095 at $1'$; the data are 1.9–2.3σ below the band at $1.6'$–$2.9'$. For BGS the band is 1.033–1.161 at $1'$ (mean 1.079) against 0.947 ± 0.109, and the data are 0.4–1.1σ below the band at every aperture. With v1 bands the same comparison gave up to 2.1σ and 0.3–1.1σ.
- The host-mass weighting (`mh`) behaves as in the mass-weighted record ($r^{\rm raw}_{gm}$ falls to 0.53–0.58, $C_{\mathcal F}(1')$ overshoots to 0.98–1.05); its numbers are in the analysis text.

## 4. The predictions, scored

| # | prediction | verdict | measured |
|---|---|---|---|
| P1 | $C(1')$ rises by 0.00–0.04 in 4/4 runs at $z\approx0.5$ | **fails** | +0.051 (TNG300-1), +0.015, +0.007, −0.012 (fgas−8σ) |
| P1 | $C(6')$ within 0.01 of v1 in 4/4 | holds | +0.000, +0.000, +0.003, +0.005 |
| P2 | Ordering fiducial < Jet < fgas−8σ at $1'$, $z\approx0.5$ | holds | 1.121, 1.148, 1.155 |
| P3 | Cross-run scatter below 10 per cent | holds | 4.7 per cent |
| P3 | 0.8–1.5 times the v1 value | holds | 1.04 |
| P3 | Cross-code scatter below 3 per cent | holds, narrowly | 2.9 per cent (v1: 0.9). In the records' measure this is 4.1 per cent against 1.3 |
| P4 | Spread of $W(1')$ across the FLAMINGO variants below 0.01 | **fails**, marginally | 0.0104 |
| P4 | $M(1')$ ordered fiducial < Jet < fgas−8σ | holds | 1.061, 1.088, 1.104 |
| P4 | $W(1')$ within 0.03 of v1 | holds | +0.018, +0.008, +0.004, −0.007 |
| P5 | $Y_{bm}/Y_{em}(1')$ at least v1's in 4/4 | holds | ratios 1.053, 1.135, 1.140, 1.166 |
| P5 | By no more than 20 per cent | holds | largest 16.6 per cent |
| P5 | Within 3 per cent of v1 at $6'$ | holds | at most 0.6 per cent |
| P6 | $C_{\mathcal F}(1')$ falls in at least 7/8 cells | holds | 8/8 |
| P6 | $W(1')$ changes by less than 0.01 | holds | at most 0.0042 |
| P7 | Simulated shift above 1 in 4/4 | holds | 1.057–1.090 |
| P7 | Range within 0.03 of v1's at both ends | holds | against 1.070–1.083 for the fiducial sample. The predictions file quoted 1.051–1.089, which is the band over both densities; the test holds against either |
| P8 | TNG300-1 above FLAMINGO fiducial by 5–15 per cent at $1'$, $z\approx0.26/0.30$ | holds | +13.4 per cent |
| A4 | $C=WM$ and map-level against exact $C$ to $10^{-9}$ | holds | $2.2\times10^{-16}$, $7.2\times10^{-13}$ |

The P1 prior was wrong in a specific way: the change of $C(1')$ is not a uniform rise following a rising $C(k)$. It depends on how each run's $C(k)$ continues above $k\approx7\,h\,{\rm Mpc}^{-1}$, which v1 did not reach.

## 5. Interpretation (provisional)

- The v2 filter weights wavenumbers 21 per cent higher than v1 at $1'$ ($k_{50}$ 5.65 against 4.66 $h\,{\rm Mpc}^{-1}$ at $z\approx0.5$). Everything that moves at $1'$ is consistent with that: the mediation term follows each run's $C(k)$ to higher $k$ (TNG300-1's keeps rising, to 1.148; FLAMINGO's flatten or turn over), and the electron-to-baryon step grows because the stars weigh more at small scales.
- The worse cross-code agreement at $z\approx0.5$ comes from TNG300-1 alone moving up at $1'$ (+0.051) while FLAMINGO fiducial moves by +0.015. At $1.6'$ and beyond the two codes agree as before (F1). **Not checked:** whether the two runs are equally well resolved over 7–9 $h\,{\rm Mpc}^{-1}$ in the projected maps.
- At $z\approx0.26/0.30$ the $1'$ aperture now responds out to 14 $h\,{\rm Mpc}^{-1}$, where FLAMINGO's $C(k)$ drops below 1. That produces the non-monotonic FLAMINGO curves and the larger scatter there. **Not checked:** resolution, as above, and the snapshot mismatch (O-22) still stands between the two codes.
- The weighting result is unchanged in kind, so the difference between the simulated and measured $f_{\rm gas}$ shift is not a v1-against-v2 artefact. The other candidates of `lensing_mstarweight.md` §4 remain untested.

## 6. Open points

- **Gate A under the v2 filter.** The four-run scatter passes at every slice. The code difference at $z\approx0.5$ went from 1.3 to 4.1 per cent and at $z\approx0.26/0.30$ from 9.3 to 13.0 per cent. D-18's verdict was written for v1; whether it carries over as stated is the user's call.
- **The smallest aperture.** Most of what changed sits at $1'$, where the filter reaches $k\approx9$ ($z\approx0.5$) and 14 $h\,{\rm Mpc}^{-1}$ ($z\approx0.26/0.30$). The back-reaction is measured over 0.5–7 $h\,{\rm Mpc}^{-1}$ only (D-21), and the resolution of the runs at those wavenumbers has not been examined.
- **The beam.** These factors are unbeamed, for the beam-compensated $f_{\rm gas}$ (BGS and LRG bin 1). Folding the beam into the calibration, which would also serve LRG bins 2–4, is O-12 and was not done (user decision).
- **Errors on the weighted quantities.** As in the mass-weighted record: no jackknife on the weighted $C_{\mathcal F}$, the gains or the shift.
- **Not redone under the v2 filter:** $\Upsilon$, the Park et al. transform, the difference of Gaussians, Route A, the host-mass split of $C_{\mathcal F}$, the $C(x)$ regression (O-03) and the density swap (O-06).
- **The option-off regeneration** of the v1 products was not run (check 3 covers it through the in-pass comparison and the unit tests).

## 7. Code review (2026-12-08, before the commit)

No critical finding. Two fixes followed, neither of which changes a number (the analysis text and the five remade figures were regenerated and are identical):

- A non-finite ratio now fails the regression checks of `make_calibration_factor.py` and `make_ck_spectra.py` and acceptance check 4, where Python's `max()` would have dropped a NaN silently. Every stored amplitude and regression value of the 24 products is finite, so no product was affected.
- `plot_paper_outline.py` refuses a calibration file that failed its regression check; `make_ck_spectra.py` returns a failed check, instead of comparing misaligned apertures, when a run's grid is not on the reference grid.

Left as it is: F7 of the outline reads the measurement's figure data from a git-ignored file of DESIxHSC-Lensing (`figures/2026-12/12-04/mstarweight_lensing/mstarweight_gains_fgas_shift_data.txt`); acceptance check 5 lives in a git-ignored scratch script.
