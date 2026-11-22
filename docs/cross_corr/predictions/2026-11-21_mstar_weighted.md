# Mass-weighted galaxy samples: predictions

**Written 2026-11-21, before any run.** This is the dated predictions file that `decisions.md` D-20 requires. Each item states the test, the threshold and my prior. Thresholds are fixed here and are not to be moved after the runs; the results go into `records/mstar_weighted_record.md`, scored against this file.

## The question

The ThumbStack kSZ stacks were re-run with each galaxy weighted by $M_*^{2/3}$ and by $M_*^{2/3}+M_{\min}^{2/3}$, $M_{\min}$ the mean linear $M_*$ of the lowest 10 per cent (ThumbStack_kSZ `docs/mstar_weighted_ksz.md`, 2026-11-21). The motivation was "too much stochasticity at the low-mass end". The question here is the simulation side: with the galaxies weighted the same way, do the galaxy-field coefficients and the calibration factor move towards 1? If they do, the weighting gives a cleaner tracer for the further analysis.

A weighted stack is exactly a map-level amplitude of a weighted galaxy field (formalism §5.3, D-01):
$$
n_w(\mathbf x)=\sum_i w_i\,\delta^3_{\rm D}(\mathbf x-\mathbf x_i),\qquad \delta_{g_w}=n_w/\bar n_w-1 ,
$$
so every quantity below is the Round 3A one with $g\to g_w$. The continuous fields $m$, $b$, $e$ are unchanged, so $r_{bm}$, $r_{em}$ and $Y_{mm}$ cannot move; only $r_{gX}$, $C(k)$ and $C_{\mathcal F}$ can.

**Samples.** The fiducial and alternative SHAM samples of Round 3A at both snapshots ($5\times10^{-4}$ and $10^{-3}$ (cMpc$/h)^{-3}$; $z\approx0.5$: TNG300-1 and FLAMINGO snapshot 67; $z\approx0.26/0.30$: TNG300-1 snapshot 80, FLAMINGO snapshot 71). Each is taken unweighted and with three weightings of the same objects:

| label | $w$ | mass |
|---|---|---|
| (none) | 1 | |
| `ms23` | $M_*^{2/3}$ | `SubhaloMStar`, total bound stellar mass, the SHAM ranking mass |
| `ms23f10` | $M_*^{2/3}+M_{\min}^{2/3}$ | $M_{\min}$: mean linear $M_*$ at or below the 10 per cent quantile of that sample, as for the data |
| `mh` | $M_{\rm host}$ | parent FoF `GroupMass`, the mass of the $5\times10^{14}$ cap and of the Round 3A lo/hi split; every galaxy of a host gets the full host mass |

`mh` is a reference for what an ideal mass tracer could do, not a data weighting. Its choices (FoF mass, power 1, satellites carrying their host's mass) are recorded in `decisions.md` D-23 and are reversible in the config.

**Shot noise.** The Poisson level of $\delta_{g_w}$ is $S_w=A/N_{\rm eff}$, with $N_{\rm eff}=(\sum w)^2/\sum w^2$. The self-pair term of a filtered auto is $K(0)/\bar n_{\rm eff}$. Both are tested in `tests/test_mstar_weighted.py`.

## Statistics, defined before the run

Spectra are in 12 log bins per decade, $h/$Mpc, as `round3a_ck_analysis.harmonic_C`. Quoted wavenumbers are $k=1,2,3.5,5,7\,h/$Mpc and $\Delta\Sigma(1')$'s response range $k_{05}$–$k_{95}$, as Round 3A.

- $r^{\rm raw}_{gX}(k)=P_{gX}/\sqrt{P^{\rm raw}_{gg}P_{XX}}$, shot noise **included**, $X\in\{m,b,e\}$ ($m$ = CDM, Convention C). It is bounded by 1, and $1/(r^{\rm raw}_{gm})^2-1=\sigma^2/(\beta^2P_{mm})$ is the stochasticity relative to the signal. **This is the headline statistic** (user decision 2026-11-21).
- $\mathcal E(k)=\sigma^2(k)/S_w$, with $\sigma^2=P^{\rm raw}_{gg}-P_{gm}^2/P_{mm}$: the stochasticity in units of the sample's own Poisson level; $\mathcal E<1$ is sub-Poisson.
- $r^{\rm sub}_{gX}(k)$, with $P_{gg}-S_w$ in place of $P^{\rm raw}_{gg}$, and the doubly filtered $\tilde r_{gX}$ (formalism Eq. 40, self-pairs removed): the records' convention, kept for continuity. Neither is bounded by 1 for a sub-Poisson sample (`records/round3a_record.md`, Stage 2).
- $C(k)$ (baryons, Convention C) and the filtered $C_{\mathcal F}$, $W_{\mathcal F}$, $M_{\mathcal F}$ for $\Delta\Sigma$ at $1'$; the filtered $r^{\mathcal F}_{gm}$, $r^{\mathcal F}_{gb}$ (Eq. 37).
- "Moves towards 1" means $|q-1|$ falls by more than 10 per cent of the unweighted value. There are no error bars: the weighted and unweighted samples share every field and every object, so the comparison is paired, but its scatter is not measured (as for $C(k)$ in Round 3A).

## Already seen, so not predictions

Recorded so that nobody mistakes them for tests passed (all from `records/round3a_record.md`, Stage 2, unweighted samples):

- $C(k)$ for the low-host-mass half of the fiducial sample is 1.2–1.36. The high half is within about 1 per cent of 1 in TNG300-1 and FLAMINGO fiducial, and 6–10 per cent off in Jet and fgas$-8\sigma$.
- $r^{\rm raw}_{gm}$ is 0.34–0.93 at every $k$ for the fiducial sample. $r^{\rm sub}_{gm}$ rises from 1.02 at $0.1$ to 3 at $7\,h/$Mpc, and $\tilde r_{gm}$ is 2.2–3.3 at the smallest scale.
- The fiducial samples' clustering beyond Poisson is 5–20 per cent of the Poisson level above $2\,h/$Mpc.
- Data side: $N_{\rm eff}/N$ of $M_*^{2/3}$ is 0.89–0.92 for the LRG bins and 0.73 for BGS (CIGALE masses).

No weighted quantity, catalogue-only ones included, was computed before this file was written.

## Acceptance checks (must pass before anything is interpreted)

| check | threshold |
|---|---|
| Regression of `fid` against the committed round-two `calibration_*.npz` (built into `make_ck_spectra.py`) | `reg_pass` true: relative difference $<10^{-9}$, $N$ and $\bar n_{\rm pix}$ identical |
| `fid` and `alt` against the Round 3A `ck_spectra_*.npz`: every `P2D_*`, `Yx_*` and `Ymed_*` of those samples, and the continuous-field arrays | relative difference $<10^{-12}$ |
| `shot_<s>` against `area / meta_n_eff_<s>` for every weighted sample | $<10^{-12}$ |
| Binned-split closure ($C_{\mathcal F}$ from binned spectra against the exact one, $\Delta\Sigma$, $1'$–$6'$) for each weighted sample | no worse than the unweighted sample's in the same file, and $<0.5$ per cent |
| Unit tests `tests/test_mstar_weighted.py`, `tests/test_round3a.py` | all pass |

## Predictions

**P1. Effective numbers.**
- `ms23`: $N_{\rm eff}/N$ in $[0.75, 0.93]$ for every sample, and lower for the $10^{-3}$ sample than for $5\times10^{-4}$ in every run and snapshot, because it reaches further down the mass function.
- `ms23f10`: above `ms23` in every case.
- `mh`: in $[0.15, 0.6]$.
- *Prior reasoning:* above a SHAM threshold the stellar-mass function is a steep tail; for $dn/d\ln M_*\propto M_*^{-\alpha}$ with $\alpha=2$–$2.5$, $M_*^{2/3}$ gives 0.75–0.87.

**P2. The headline, $r^{\rm raw}_{gm}(k)$.**
- `mh` raises $r^{\rm raw}_{gm}$ at every quoted $k$ in all eight run–snapshot cells (fiducial sample), by at least 0.03 at $k\ge2\,h/$Mpc.
- `ms23` changes it by at most $\pm0.03$ at every quoted $k$, upwards at $k\le2\,h/$Mpc in at least six of eight cells.
- `ms23f10` lies between unweighted and `ms23`.
- $r^{\rm raw}_{gb}$ and $r^{\rm raw}_{ge}$ move in the same direction as $r^{\rm raw}_{gm}$ for each weighting in at least six of eight cells.
- *Prior:* the stellar-mass weights span too narrow a range to change the noise-to-signal much; the host-mass weights upweight the haloes that carry the matter.

**P3. Sub-Poisson stochasticity.**
- `mh` gives a lower $\mathcal E(k)$ than unweighted at $k=2$–$7\,h/$Mpc in all eight cells (fiducial sample).
- `ms23` lowers it by less than 20 per cent of its unweighted value.
- As a consequence, $r^{\rm sub}_{gm}$ and $\tilde r_{gm}$ move **further above** 1 under `mh` in at least six of eight cells. A move of the subtracted coefficients away from 1 is therefore expected and is not a failure of the weighting.

**P4. $C(k)$.** Let $D=\mathrm{median}\,|C(k)-1|$ over $\Delta\Sigma(1')$'s $k_{05}$–$k_{95}$.
- `mh` lowers $D$ (moves $C$ towards 1 by the 10 per cent rule) in at least seven of eight cells, for the fiducial sample, and likewise for the alternative sample.
- `ms23` lowers it in at least six of eight, by less than `mh` in each.
- *Prior reasoning:* Round 3A put the excess in the low-host-mass half, and both weightings shift weight away from it, `mh` much more.

**P5. The filtered split at $1'$** ($\Delta\Sigma$, baryons, Convention C, fiducial sample).
- Under `mh`, $C_{\mathcal F}(1')$ moves towards 1 in all eight cells, and the change is carried by $M_{\mathcal F}$: $|\Delta\ln M_{\mathcal F}| > |\Delta\ln W_{\mathcal F}|$ in at least six of eight.
- $|\Delta W_{\mathcal F}|\le0.02$ for every weighting and cell.

**P6. The feedback ordering survives.**
- At $z\approx0.5$, the spread across the three FLAMINGO variants of $C_{\mathcal F}(\Delta\Sigma,1')$ shrinks by less than half under `mh`, and the ordering fiducial < Jet < fgas$-8\sigma$ is kept.
- *Prior reasoning:* the high-host-mass half of Round 3A is already 6–10 per cent off in the strong-feedback runs, and upweighting it cannot remove that.

## What would change the conclusion

- **If P2 fails for `mh`:** even the ideal mass weighting does not reduce the galaxy stochasticity relative to the matter at these scales. The stellar-mass weighting would then have no simulation-side support beyond the data SNR gain.
- **If P4 fails for `mh`:** the mediation failure is not a low-host-mass effect after all, and the Round 3A reading (halo-mass-dependent depletion) needs revisiting.
