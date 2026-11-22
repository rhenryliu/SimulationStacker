# Mass-weighted galaxy samples: record

**Written 2026-11-21, append-only.** Scored against `predictions/2026-11-21_mstar_weighted.md` (written before the run); the choices are in `decisions.md` D-23. Every number below comes from `data/cross_corr_C/mstar_weighted/mstar_weighted_analysis.txt` (the analysis output) unless another source is named.

## Summary

- **$M_*^{2/3}$ weighting moves the galaxy-field coefficients and the calibration factor towards 1, in all eight run–snapshot cells and for both number densities.**
  - Over $\Delta\Sigma(1')$'s response range, the median $r^{\rm raw}_{gm}$ rises from 0.67–0.71 to 0.79–0.84 (fiducial samples).
  - The stochasticity relative to the signal, $1/(r^{\rm raw})^2-1$, falls by about half.
  - The median $|C(k)-1|$ falls from 0.049–0.120 to 0.007–0.055.
  - $C_{\mathcal F}(\Delta\Sigma,1')$ falls from 1.105–1.249 to 1.046–1.129. The fall is carried by the mediation term $M_{\mathcal F}$; the window term $W_{\mathcal F}$ changes by at most 0.004.
  - The effect is about five times larger than predicted (P2).
- **The 10 per cent floor keeps about three-quarters of the gain** in $r^{\rm raw}_{gm}$ (0.75–0.78 of the `ms23` change; $r^{\rm raw}_{gm}$ 0.77–0.82), as in the data, where it gave up a share of the amplitude gain.
- **The host-mass weighting as defined moves $r^{\rm raw}$ the other way** (0.55–0.60), and overshoots $C$ below 1 (0.91–0.96 at $k\approx3.5$–$5\,h/$Mpc).
  - With every galaxy carrying its host's full FoF mass, hosts above $10^{14}\,M_\odot/h$ hold 41 per cent of the weight (TNG300-1, $z\approx0.5$; against 8 per cent unweighted).
  - The per-host effective number is about 290 against 2,836 unweighted, so the field is dominated by a few hundred clusters and is super-Poisson at $k\lesssim3\,h/$Mpc.
  - This is a property of the chosen definition, not of halo-mass weighting in general (see Open points).
- **Acceptance is not clean on one pre-registered clause.** The binned-split closure is below 0.15 per cent everywhere (threshold 0.5 per cent). But in 12 of 48 weighted sample–cell pairs it is marginally worse than the unweighted sample's, which the predictions file required it not to be (§2). The quantities quoted above do not use the binned route.

## 1. What was run

| item | value |
|---|---|
| code | `scripts/cross_corr/make_ck_spectra.py` with `round3a.weightings` (new, off by default); `round3a_lib.galaxy_weights`, `effective_number` |
| configs | `scripts/configs/cross_corr/mstar_weighted_z05.yaml`, `mstar_weighted_z026.yaml` (`stack` and `simulations` identical to `round3a_*.yaml`; `mass_split: false`) |
| runner | `scripts/cross_corr/runINT_mstar_weighted.sh` |
| job | 61760874, interactive QOS, 1 CPU node, 35 min 56 s, peak 124 GB (`seff`); TNG300-1 $z\approx0.5$ first as the smoke test (1.3 min) |
| log | `/pscratch/sd/r/rhliu/logs/mstar-weighted-20261121-172326.log` |
| outputs | `data/cross_corr_C/mstar_weighted/ck_spectra_<run>_<snap>_yz.npz` (eight files) |
| analysis | `scripts/cross_corr/mstar_weighted_analysis.py` (login node); `data/cross_corr_C/mstar_weighted/mstar_weighted_analysis.{txt,npz}`; figures `figures/2026-11/11-21/mstar_weighted_{spectra,filtered}_{z05,z026}_{fid,alt}.png` (git-ignored) |
| tests | `tests/test_mstar_weighted.py` (19) and `tests/test_round3a.py` (56): 75 passed |

**Samples.** At $z\approx0.5$ the fiducial sample (`fid`) is LRG-like, $5\times10^{-4}$, and the alternative (`alt`) is BGS-like, $10^{-3}$. At $z\approx0.26/0.30$ the two are swapped. The weighted samples hold the same objects as their base. The review nits in `make_ck_spectra.py` (a `base` key, a duplicate-base guard, docstrings) were applied after the run. Rerunning TNG300-1 $z\approx0.5$ with the final code (job 61762173, to `scratch/mstar_weighted_rerun/`, git-ignored) reproduces the stored file bit for bit: all 588 arrays.

## 2. Acceptance checks

| check | result |
|---|---|
| Regression of `fid` against the round-two `calibration_*.npz` | **pass**, all eight files; worst relative difference $1.5\times10^{-12}$ (log) |
| `fid`, `alt` and the continuous-field arrays against the Round 3A `ck_spectra_*.npz` (116 arrays per file: `P2D_*`, `Yx_*`, `Ymed_*`, `eta_*`, `w_*`, `k0_*`, `k_mean`, `counts`) | **pass**: bit-identical |
| `shot_<s>` against `area / N_eff` | **pass**: exact |
| Binned-split closure for each weighted sample: $<0.5$ per cent | **pass**: worst $1.43\times10^{-3}$ |
| ... and no worse than the unweighted sample's in the same file | **fails** in 12 pairs (below) |
| Unit tests | **pass** (75) |

The closure failures are TNG300-1 $z\approx0.5$ (`fid_mh` $1.11\times10^{-3}$ against `fid` $7.39\times10^{-4}$, and `alt_mh`), FLAMINGO fgas$-8\sigma$ $z\approx0.5$ (`ms23` and `ms23f10` of both samples, e.g. $8.25\times10^{-4}$ against $7.90\times10^{-4}$), and TNG300-1 $z\approx0.26$ (all six weighted samples, e.g. `fid_ms23` $3.90\times10^{-4}$ against $3.23\times10^{-4}$).

The check compares the binned approximation of $C_{\mathcal F}$ with the exact Parseval sum. The "no worse" clause was badly posed: margins of $10^{-5}$–$10^{-4}$ are noise in the binning error. The predictions file says the checks must pass before interpretation, and its thresholds are not moved after the run. **Whether to accept the results on the 0.5 per cent clause alone is the user's decision.** No reported quantity uses the binned route. $r^{\rm raw}$, $\mathcal E$ and $C(k)$ come straight from the spectra, and $C_{\mathcal F}$, $W_{\mathcal F}$ and $M_{\mathcal F}$ from the exact sums.

**Not in the acceptance wording.** The doubly filtered `Y2_*_fid` rows differ from Round 3A's at $2\times10^{-16}$ (`bg`) to $6\times10^{-12}$ (`gg`, after the self-pair cancellation, largest for the DoG kernels). The cause is BLAS summing a 38-row matrix in a different order than the earlier 6-row one (code review, 2026-11-21).

**Known answer, after the run** (`scratch/mstar_weighted_shuffle_check.py`, git-ignored; TNG300-1 $z\approx0.5$, `fid`). The same $M_*^{2/3}$ weight values, shuffled among the same galaxies, give $r^{\rm raw}_{gm}$ = 0.60–0.68 over $k=1$–$7\,h/$Mpc, in three draws. That is below unweighted (0.65–0.73 in that script's binning), as the extra shot noise of uncorrelated weights should give; the real weights give 0.74–0.83. The gain therefore comes from the weights tracking each galaxy's mass, not from a misalignment of weights and positions.

## 3. Results

**Effective numbers** ($N_{\rm eff}/N$):

| sample | `ms23` | `ms23f10` | `mh` |
|---|---|---|---|
| $5\times10^{-4}$ | 0.814–0.835 | 0.921–0.935 | 0.283–0.322 |
| $10^{-3}$ | 0.775–0.821 | 0.900–0.929 | 0.213–0.247 |

$\log_{10}M_{\min}$ ($M_\odot/h$) is 10.77–11.24. The data's $M_*^{2/3}$ gives 0.89–0.92 (LRG) and 0.73 (BGS): the SHAM samples sit between them.

**Harmonic space, fiducial samples, over $\Delta\Sigma(1')$'s $k_{05}$–$k_{95}$.** That range is 1.80–7.37 $h/$Mpc at $z\approx0.5$ and 2.51–11.65 at $z\approx0.26/0.30$. Each cell gives the median $r^{\rm raw}_{gm}$ / median $|C(k)-1|$:

| cell | unweighted | `ms23` | `ms23f10` | `mh` |
|---|---|---|---|---|
| TNG300-1 $z\approx0.5$ | 0.708 / 0.068 | 0.806 / 0.010 | 0.784 / 0.024 | 0.600 / 0.048 |
| FLA fid $z\approx0.5$ | 0.709 / 0.049 | 0.809 / 0.007 | 0.784 / 0.012 | 0.600 / 0.072 |
| FLA Jet $z\approx0.5$ | 0.687 / 0.082 | 0.793 / 0.027 | 0.766 / 0.048 | 0.592 / 0.043 |
| FLA fgas$-8\sigma$ $z\approx0.5$ | 0.700 / 0.109 | 0.800 / 0.055 | 0.775 / 0.072 | 0.592 / 0.037 |
| TNG300-1 $z\approx0.26$ | 0.714 / 0.120 | 0.843 / 0.022 | 0.815 / 0.051 | 0.575 / 0.051 |
| FLA fid $z\approx0.30$ | 0.695 / 0.083 | 0.832 / 0.012 | 0.799 / 0.032 | 0.555 / 0.062 |
| FLA Jet $z\approx0.30$ | 0.671 / 0.058 | 0.813 / 0.023 | 0.777 / 0.034 | 0.549 / 0.027 |
| FLA fgas$-8\sigma$ $z\approx0.30$ | 0.687 / 0.068 | 0.824 / 0.040 | 0.790 / 0.049 | 0.550 / 0.023 |

The alternative samples behave the same way: $r^{\rm raw}_{gm}$ 0.673–0.731 → 0.784–0.848 under `ms23`, and $|C-1|$ 0.056–0.099 → 0.010–0.057.

- **The other gas legs move together with $r^{\rm raw}_{gm}$.** Under `ms23`, $r^{\rm raw}_{gb}$ and $r^{\rm raw}_{ge}$ rise by about 0.1 at every quoted $k$, in every cell (`fid`).
- **The weighting does not undo the feedback.** $r^{\rm raw}_{ge}$ still falls with $k$ and with feedback strength: at $7\,h/$Mpc it is 0.267 → 0.311 for fgas$-8\sigma$ $z\approx0.5$.
- **Stochasticity.** $\mathcal E=\sigma^2/S_w$ at $k=2$–$7\,h/$Mpc (`fid`) falls from 0.56–0.68 to 0.33–0.51 under `ms23`. Under `mh` it is 0.86–1.77, super-Poisson at $k\lesssim3.5$.
- **The Poisson-subtracted coefficients move further above 1 under `ms23`** ($r^{\rm sub}_{gm}$ at $7\,h/$Mpc: 2.30–2.93 → 2.62–3.23), as the predictions file warned. Under `mh` they fall to about 1 (1.15–1.38).

**Filtered, $\Delta\Sigma$ at $1'$, fiducial samples** (baryons, Convention C):

| quantity | unweighted | `ms23` | `ms23f10` | `mh` |
|---|---|---|---|---|
| $C_{\mathcal F}$ | 1.105–1.249 | 1.046–1.129 | 1.066–1.164 | 0.956–1.036 |
| $M_{\mathcal F}$ | 1.041–1.160 | 0.996–1.066 | 1.015–1.082 | 0.932–0.994 |
| $W_{\mathcal F}$ | 1.028–1.077 | 1.028–1.076 | 1.028–1.076 | 1.012–1.048 |

- **The feedback ordering survives.** At $z\approx0.5$, $C_{\mathcal F}(1')$ is 1.046 (fiducial), 1.086 (Jet) and 1.124 (fgas$-8\sigma$) under `ms23`, against 1.105, 1.138 and 1.166 unweighted. The weighting lowers all three by 0.04–0.06 but not the feedback dependence: the spread grows from 0.061 to 0.078.
- **By $6'$** $C_{\mathcal F}$ is within 0.01 of 1 in TNG300-1 and FLAMINGO fiducial under `ms23` at $z\approx0.5$.

## 4. The predictions, scored

Operationalisations chosen after the predictions were written, where its wording left a choice (code review, 2026-11-21):

- "Move in the same direction" (P2, $r_{gb}$, $r_{ge}$) is the sign of the mean change over the five quoted $k$.
- The `ms23` "<20 per cent" (P3) and the "$k=2$–7" (P3) are evaluated at the quoted points $k=2$, 3.5, 5, 7.
- "$r^{\rm sub}$ further above 1" is the median over $\Delta\Sigma(1')$'s range, $r_{\rm mh}>r_{\rm unw}$.
- $\tilde r_{gm}$ is read at $\Delta\Sigma$, $R=1'$.

| id | prediction | outcome |
|---|---|---|
| P1 | `ms23` $N_{\rm eff}/N\in[0.75,0.93]$ | **held** (0.775–0.835) |
| P1 | lower for $10^{-3}$ than $5\times10^{-4}$ | **held**, 8/8 |
| P1 | `ms23f10` above `ms23` | **held**, 16/16 |
| P1 | `mh` in $[0.15,0.6]$ | **held** (0.213–0.322) |
| P2 | `mh` raises $r^{\rm raw}_{gm}$ everywhere | **failed**, 0/8: it lowers it |
| P2 | `ms23` changes it by at most $\pm0.03$ | **failed**: up to +0.147 |
| P2 | `ms23` raises it at $k\le2$ in $\ge6/8$ | **held**, 8/8 |
| P2 | `ms23f10` between | **held**, 8/8 |
| P2 | $r_{gb}$, $r_{ge}$ move with $r_{gm}$, $\ge6/8$ | **held** for `ms23` and `ms23f10` (8/8); **failed** for `mh` (3/8) |
| P3 | `mh` lowers $\mathcal E$ at $k=2$–7 | **failed**, 0/8: it raises it |
| P3 | `ms23` lowers $\mathcal E$ by $<20$ per cent | **failed**, 0/8: by 20–45 per cent |
| P3 | `mh` moves $r^{\rm sub}_{gm}$, $\tilde r_{gm}$ further above 1 | **failed**, 0/8: they fall to about 1 |
| P4 | `mh` moves $C(k)$ towards 1, $\ge7/8$ | **held** for `fid` (7/8); **failed** for `alt` (6/8) |
| P4 | `ms23` moves $C(k)$ towards 1, $\ge6/8$ | **held**, 8/8 |
| P4 | `ms23` by less than `mh` in every cell | **failed**, 2/8: `ms23` gets closer to 1 in six |
| P5 | `mh` moves $C_{\mathcal F}(1')$ towards 1 | **held**, 8/8 |
| P5 | carried by $M_{\mathcal F}$, $\ge6/8$ | **held**, 8/8 |
| P5 | $\lvert\Delta W_{\mathcal F}(1')\rvert\le0.02$ for every weighting | **failed** on `mh` (0.029); `ms23` and `ms23f10` $\le0.004$ |
| P6 | FLAMINGO spread of $C_{\mathcal F}(1')$ shrinks by less than half (`mh`) | **held** (0.061 → 0.067) |
| P6 | ordering kept (`mh`) | **held** |

**What the failures mean.**
- **My model of the host-mass weighting was wrong.** I treated it as an ideal mass tracer, but as defined it is a cluster-weighted tracer (Summary).
- **I underestimated the stellar-mass weighting.** The prior reasoned from the narrow range of the weights ($N_{\rm eff}/N\approx0.8$). The weights correlate strongly with host mass, which the 1-halo cross power at these $k$ follows.

## 5. Interpretation (provisional)

- **What the weighting removes.** $M_*^{2/3}$ weighting removes about half of the galaxy stochasticity relative to the matter, and most of the mediation failure in $C$, at the scales the $\Delta\Sigma$ filter sees. It does both without touching the window term.
- **Consistency with Round 3A.** This is what Round 3A's host-mass split suggests: $C(k)$ for the low-host-mass half was 1.2–1.36 and for the high half close to 1, and the weights shift the sample towards the latter.
- **Bearing on the programme.** A mass-weighted tracer would need a smaller calibration $C$, but not a less feedback-dependent one. The spread of $C_{\mathcal F}(1')$ across the FLAMINGO variants at $z\approx0.5$ widens from 0.061 unweighted to 0.078 under `ms23`, so the feedback prior (D-14) still applies.
- **Caveats.** No errors (D-23); four runs, two codes (D-18); `SubhaloMStar` has no measurement scatter, unlike CIGALE masses, so the simulated gain is an upper bound for the data. The data's weighted kSZ stack enters $f_{\rm gas}$ or Route B only if the lensing $\Delta\Sigma$ is weighted the same way. In $C$ that is automatic, since $Y_{gm}$ here uses the same weights.

## 6. Open points

- **The host-mass definition.** A reference closer to an ideal mass tracer would give each host a total weight $M_{\rm host}$, split among its sample galaxies ($w_i=M_{\rm host}/N_{\rm gal,host}$), or weight centrals only. Not run; the user's call (D-23 is provisional on this).
- **The closure clause of §2.** Accept on the 0.5 per cent threshold, or record the failure as disqualifying. The user's call.
- **Errors.** A paired jackknife on $r^{\mathcal F}$ and $C_{\mathcal F}$ (`make_calibration_factor.py` with the same weights) was deferred (step 5 of the plan).
- **The stellar-mass definition.** Aperture stellar masses (30 or 50 kpc), closer to CIGALE's, were not tried.
