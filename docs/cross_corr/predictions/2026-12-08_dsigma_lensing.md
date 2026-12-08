# The v2 filter (`DSigma_lensing`) in the cross-correlation programme: predictions

**Written 2026-12-08, before any run.** This is the dated predictions file that `decisions.md` D-20 requires. Each item states the test, the threshold and my prior. Thresholds are fixed here and are not moved after the runs; the results go into `records/dsigma_lensing_record.md`, scored against this file.

## The question

Every filtered result of the programme so far uses the v1 filter (`DSigma`): the mean inside $R$ minus the mean in the ring $[R, R+0.75']$. The $f_{\rm gas}$ measurement has used the v2 filter (`DSigma_lensing`) since 2026-10-23, and on 2026-12-08 the user decided that the programme uses it too. The question is what the calibration factor, its window and mediation parts, the electron-to-baryon step and the stellar-mass weighting look like under it.

**The v2 filter.** For aperture $R_i$ it is the area-weighted mean of the local $\Delta\Sigma(R)=\bar\Sigma(<R)-\Sigma(R)$ over the lensing bin $[a_i,b_i]$ whose geometric mean is $R_i$ (`filters.delta_sigma_lensing_weights`). As a radial kernel on the map:
$$
W_i(\theta)=\frac{1}{\pi(b_i^2-a_i^2)}\times
\begin{cases}2\ln(b_i/a_i) & \theta<a_i\\ 2\ln(b_i/\theta)-1 & a_i\le\theta<b_i\\ 0 & \theta\ge b_i\end{cases},
\qquad
\hat W_i(k)=\frac{2}{b_i^2-a_i^2}\int_{a_i}^{b_i}J_2(kR)\,R\,dR .
$$
It is compensated ($\hat W_i(0)=0$), linear, and has no ring width. The nine apertures are the data's, $1'$–$6'$ in steps of $0.625'$, and the edges are built as the stacker builds them (`utils.bins_from_geomean_monotonic`, `pick='geom'`): 0.7406, 1.3503, 1.9556, 2.5888, 3.1929, 3.8367, 4.4350, 5.0874, 5.6789, 6.3392 arcmin.

**Scope (user decisions, 2026-12-08).**

- No beam in the calibration: the factors are for the beam-compensated $f_{\rm gas}$, whose simulated counterpart is the unbeamed ratio filtered on the map grid. The 0.25′ stamps of the production filter act on the beamed numerator only and are absorbed in $C_{\rm beam}$, so they do not enter here.
- All four slices for $C$ with jackknife errors; the window/mediation split, the response ranges and the weighted samples at $z\approx0.5$ and $z\approx0.26/0.30$, as Round 3A and the mass-weighted run.
- Not redone: $\Upsilon$, the Park et al. transform, the difference of Gaussians, Route A, the round-one r-profiles.
- The map-level estimator centres the kernel on the pixel that holds each galaxy; the production stacker centres it on the galaxy's true position. The difference is measured (acceptance check 5); it is not corrected.

## Statistics, defined before the run

- $C$, $W$, $M$, $x$ and the amplitudes as in `make_calibration_factor.py` and `make_ck_spectra.py`, with the v2 kernel in place of the v1 one. Convention T unless stated.
- **Cross-run scatter** of $C$: the standard deviation over the four runs (ddof 1) over their mean, per aperture; quoted as its maximum over the nine apertures. This is the round-two statistic (`tasks_7_to_10_record.md`, Stage 6 table) on nine bins instead of twelve; the v1 value is recomputed on the same nine bins for the comparison. **Cross-code**: the same statistic over TNG300-1 and FLAMINGO fiducial only.
- **Response range** $k_{05}$–$k_{95}$ and $k_{50}$: `round3a_lib.response_quantiles_values` with the analytic $\hat W_i$ against the run's measured $P_{mm}$, FLAMINGO fiducial for the quoted range, as Round 3A.
- **Uncorrected recovery**: the mean over the nine apertures of $1/C$ (Convention C), per run, as `plot_task9.report_metrics`' `B/truth`. **Window residual**: its `smear`, the mean of $(f_m+f_bx_{\mathcal F})^2$ over the mean of $P_{tt}/P_{mm}$ at $k_{50}$, minus 1.
- Weighted samples: the statistics of `predictions/2026-11-21_mstar_weighted.md`. The **simulated $f_{\rm gas}$ shift** is $(Y_{ge}/Y_{gt})$ of the weighted sample over the unweighted one, and the gains are $Y^{w}_{ge}/Y_{ge}$ and $Y^{w}_{gt}/Y_{gt}$ (`scratch/mstar_weighted_gains.py`, 2026-11-23).

## Already seen, so not predictions

- Every v1 number in the records.
- The edges above, and the two kernels' response on pure power laws $P\propto k^{-1}$ and $k^{-1.3}$ (computed today from the analytic transforms, no simulation data): $k_{50}R$ is 1.94 (v1) against 2.42 (v2) at $1'$, a ratio 1.25; the ratio is 1.14 at $2.25'$ and 1.06 at $6'$. The v2 filter at a given aperture therefore probes smaller scales than the v1 filter, most at $1'$. The v1 value reproduces the 1.943 of `tasks_7_to_10_record.md`.
- No v2 amplitude of any simulated field was computed before this file was written.

## Acceptance checks (must pass before anything is interpreted)

| # | check | threshold |
|---|---|---|
| 1 | The pixel kernel sums to zero, and equals `filters.delta_sigma_lensing_weights` at zero offset | $<10^{-12}$ relative to the kernel's largest weight |
| 2 | The FFT of the pixel kernel against the analytic $\hat W_i(k)$ on a test grid | within the pixelization floor already measured for the v1 kernel in `tests/test_kernels.py` |
| 3 | With the option off, the calibration and spectra scripts reproduce the committed v1 products; with it on, the v1 amplitudes computed in the same pass match the committed ones at the nine shared apertures | relative difference $<10^{-9}$, $N$ and $\bar n_{\rm pix}$ identical |
| 4 | $C_{\mathcal F}=W_{\mathcal F}M_{\mathcal F}$ and the map-level $C$ (`make_calibration_factor.py`) against the exact Parseval $C$ (`make_ck_spectra.py`), v2 filter, fiducial sample | $<10^{-9}$ |
| 5 | TNG300-1, $z\approx0.5$, fiducial sample: map-level $Y_{gt}/Y_{gb}$ and $Y_{gb}/Y_{ge}$ against `SimulationStacker.stack_on_array(filterType='DSigma_lensing')` on the same cached maps and galaxies (true-position centring, no stamps) | reported per aperture against the jackknife error of $C$; if either ratio differs by more than that error at any aperture, stop and take it to the user |
| 6 | Unit tests: the existing cross_corr suites and the new kernel tests | all pass |

## Predictions

**P1. $C$ at small apertures rises, at large apertures it does not move.** Since $C(k)$ rises with $k$ and the v2 filter probes 25 per cent higher $k$ at $1'$: $C^{\rm T}_b(1')$ under v2 exceeds v1's in all four runs at $z\approx0.5$, by between 0.00 and 0.04. At $6'$ the two agree within 0.01 in all four runs. *Prior: 80 per cent for the sign at $1'$ in 4/4; 70 per cent for the 0.04 cap.*

**P2. The feedback ordering survives.** At $1'$, $z\approx0.5$: fiducial < Jet < fgas−8σ in $C^{\rm T}_b$, as under v1. *Prior: 90 per cent.*

**P3. The calibration stays viable, with a somewhat larger scatter.** The cross-run scatter of $C$ (Convention C, $z\approx0.5$, nine bins) is below 10 per cent, and between 0.8 and 1.5 times the v1 value on the same bins. The cross-code scatter at $z\approx0.5$ stays below 3 per cent. *Prior: 95 per cent for below 10; 65 per cent for the 0.8–1.5 band; 75 per cent for cross-code.*

**P4. The window term stays feedback-blind and the mediation term carries the ordering.** At $1'$, $z\approx0.5$, Convention T: the spread of $W$ across the three FLAMINGO variants is below 0.01, and $M$ is ordered fiducial < Jet < fgas−8σ. $W(1')$ is within 0.03 of the v1 value in every run. *Prior: 85 per cent for the spread; 85 per cent for the ordering; 60 per cent for the 0.03 (the v2 kernel's high-$k$ tail is longer, so the window term could move more).*

**P5. The electron-to-baryon step grows at $1'$.** $Y_{bm}/Y_{em}$ at $1'$ under v2 is at least v1's in all four runs at $z\approx0.5$ (smaller scales, more stars), by no more than 20 per cent; at $6'$ it is within 3 per cent of v1's. *Prior: 80 per cent, 65 per cent, 85 per cent.*

**P6. The weighting acts as before.** Under $M_*^{2/3}$, $C_{\mathcal F}(1')$ (Convention C, fiducial samples) falls in at least 7 of the 8 run–snapshot cells; $W(1')$ changes by less than 0.01 in every cell. *Prior: 85 per cent, 80 per cent.*

**P7. The filter does not explain the weighting tension.** The simulated $f_{\rm gas}$ shift under $M_*^{2/3}$ at $1'$, $z\approx0.5$, fiducial sample, stays above 1 in all four runs, and its range stays within 0.03 of the v1 range (1.051–1.089) at both ends. The data's shift is 0.951 ± 0.018 (LRG bins combined), so the tension with the simulations remains at $1'$. *Prior: 80 per cent that all four stay above 1; 60 per cent for the 0.03.* If this fails with the shift at or below 1, the v1-against-v2 mismatch was the explanation, which would matter more than anything else here.

**P8. Low redshift.** At $z\approx0.26/0.30$, TNG300-1 stays above FLAMINGO fiducial in $C^{\rm T}_b(1')$, by 5 to 15 per cent. *Prior: 80 per cent.*

## What would change the plan

- Acceptance check 5 failing: the map-level estimator's pixel centring is then not a faithful stand-in for the production filter, and the options (a centring correction on the galaxy-crossed amplitudes, or stacks for those amplitudes) go to the user.
- P3 failing on the 10 per cent threshold: Gate A would be reopened for the v2 filter.
