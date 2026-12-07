# The baryon–matter cross-correlation from kSZ-to-lensing ratios: paper outline

*Draft outline, 2026-12-06, written for R. H. Liu to read before drafting. Not a record and not a decision: numbers
are quoted as of 2026-12-06 from the files named in square brackets (key in Appendix A), and anything marked
**[RESULT]** or **[CITE: …]** does not exist yet. Two choices that shape the paper are open (§5, §9).*

Figures F1–F5 are made by `scripts/cross_corr/plot_paper_outline.py` (plotting only, from stored products; run from
`scripts/`), which checks each against a number in a record and writes the plotted values to `[F]`. F6 is the
weighting explainer's figure; F7 is DESIxHSC-Lensing's.

---

## Abstract (draft)

Baryonic feedback suppresses the matter power spectrum, by 11–20 per cent at $k=5\,h\,$ $Mpc^{-1}$ in the runs used
here (F3), and the suppression is set at leading order by how well the baryons trace the matter, $x = P_{bm}/P_{mm}$. We show that the
ratio of a velocity-weighted kSZ stack to the galaxy–galaxy lensing of the same galaxies, the $f_{\rm gas}$ measured
in arXiv:2609.22466, measures a filtered $x$ up to one simulation-calibrated factor $C$, which is exactly 1 when the
galaxies' correlation with the gas runs through the matter field. In TNG300-1 and three FLAMINGO feedback variants
at $0.26\le z\le1$, $C\approx1.1$ at $1'$ and $\approx1.0$ by $6'$, with a few per cent spread between runs; a 6 per
cent error on $C$ is 1.9 per cent on the suppression. We split $C-1$ into a filter-window term and a genuine
mediation failure, and show that weighting galaxies by $M_*^{2/3}$ halves the latter. Applied to DESI BGS and four
LRG bins: **[RESULT: $x^{\rm T}_{\mathcal F}(R)$ and $S(k)$]**.

---

## 1. Introduction

- **Problem.** Baryonic suppression of $P(k)$ is the leading astrophysical systematic of weak-lensing cosmology;
  hydro codes disagree on its size because they disagree on feedback **[CITE: reviews and code comparisons]**.
- **Existing handles.** X-ray/tSZ gas fractions, kSZ profiles fitted with baryonification or halo models
  **[CITE: …]**. All go through a profile model.
- **This paper.** The kSZ-to-lensing ratio is itself, up to one near-unity factor, the filtered baryon–matter
  cross-correlation. No profile fit, no halo model, no theory $P(k)$. The simulations supply only $C$, and their
  errors enter the suppression suppressed by one power of $f_b$.
- **Companion.** The $f_{\rm gas}$ paper (arXiv:2609.22466, updated release `[REL]`) measures the ratio; this paper
  turns it into $x$ and $S(k)$.
- **Plan.** §2 formalism, §3 simulations, §4 the calibration, §5 electrons vs baryons, §6 data and stellar-mass
  weighting, §7 results, §8 systematics.

---

## 2. Formalism

Notation follows `mathematical_formalism.md`: fields $g$ (galaxies), $e$ (ionized gas), $b$ (all baryons), $m$
(CDM), $t$ (total); $Y_{\alpha\beta}(R)=\int d\mu_R\,P_{\alpha\beta}$ is a filtered amplitude, $\mathcal F$ the filter.

**2.1 Suppression from $x$.** With $\delta_t = f_m\delta_m + f_b\delta_b$ ($f_b\approx0.157$),
$$
S(k)\equiv\frac{P^{\rm hydro}_{tt}}{P^{\rm DMO}} = B(k)\,\frac{P_{tt}}{P_{mm}},\qquad
\frac{P_{tt}}{P_{mm}} = (f_m+f_bx)^2 + f_b^2(1-r_{bm}^2)\frac{P_{bb}}{P_{mm}},\qquad x=\frac{P_{bm}}{P_{mm}} ,
$$
with $B=P^{\rm hydro}_{mm}/P^{\rm DMO}$ the back-reaction (F3). The stochastic second term is at worst
$2.9\times10^{-3}$ in the runs (synthesis §III.E). In **Convention T** ($m\to t$, the right
one for lensing), $x^{\rm T}=P_{bt}/P_{tt}$ and $S = f_m^2/(1-f_bx^{\rm T})^2$ (formalism Eq. 61), with no theory
spectrum and no DMO run. Both hold for filtered amplitudes, $x\to x_{\mathcal F}=Y_{bm}/Y_{mm}$, up to a window
residual.

**2.2 Route B.** Galaxy bias cancels in a ratio of two galaxy-crossed amplitudes:
$$
x^{\rm T}_{\mathcal F} = C^{\rm T}_{\mathcal F}\,\frac{Y_{gb}}{Y_{gt}},\qquad
C^{\rm T}_{\mathcal F}=\frac{Y_{bt}\,Y_{gt}}{Y_{tt}\,Y_{gb}} .
$$
$Y_{gb}/Y_{gt}$ is the kSZ/lensing ratio. Both auto-correlations $Y_{bb}$, $Y_{gg}$ and every normalisation cancel in
$C$. (Route A, $x=\frac{r_{bm}}{r_{gb}}\,Y_{gb}/\sqrt{Y_{gg}Y_{mm}}$, needs $Y_{gg}$ at arcminute scales and a
theory $Y_{mm}$; deferred.)

**2.3 Mediation.** If $\delta_b = \eta(k)\,\delta_m + \epsilon$ with $\epsilon$ uncorrelated with $\delta_m$ and
$\delta_g$, then $C(k)=P_{bm}P_{gm}/(P_{mm}P_{gb})=1$ at every $k$, for any $\eta(k)$, however strong the feedback.
$C-1$ measures the galaxy–gas connection the matter does not carry (the stacked galaxies' own AGN history).

**2.4 Window × mediation.** With $Y^{\rm med}_{gb}=\int d\mu_R\,P_{bm}P_{gm}/P_{mm}$,
$$
C_{\mathcal F} = \underbrace{\frac{Y_{bm}Y_{gm}}{Y_{mm}Y^{\rm med}_{gb}}}_{W_{\mathcal F}}\;
\underbrace{\frac{Y^{\rm med}_{gb}}{Y_{gb}}}_{M_{\mathcal F}} ,
$$
so a filtered $C_{\mathcal F}\ne1$ can come from the filter averaging over a scale-dependent $\eta(k)$ and bias
($W$) even under exact mediation, or from mediation failure ($M$; $M\equiv1$ when $C(k)\equiv1$).

**2.5 The $f_b$ lever.** $\delta S/S = 2f_b\,\delta x^{\rm T}/(1-f_bx^{\rm T})\approx0.37\,\delta x^{\rm T}$:
6 per cent on $C$ is 1.9 per cent on $S$, 20 per cent is 6 per cent (formalism §9.7). This is why a simulation
calibration is tolerable.

**2.6 What the data measure.** The paper's $f_{\rm gas}$ divides the kSZ by the lensing converted to the kSZ of gas
at the cosmic fraction ($f=1$ means $\Omega_b/\Omega_m$). It is the data's $Y_{ge}/Y_{gt}$ for the v2 filter
(`DSigma_lensing`) after beam compensation, up to the mean-density factor of the electrons (the ionized share of the
baryon mass, 0.909–0.955 in the runs at $z\approx0.5$, `[R3A-S4]`). **The data give electrons; §2.1 needs
baryons** (§5). To write out properly in the draft.

---

## 3. Simulations, samples and filters

- **Runs.** TNG300-1; FLAMINGO L1_m9 fiducial, fgas$-8\sigma$, Jet_fgas$-4\sigma$. Two code families. SIMBA and
  Illustris-1 dropped (too few SHAM galaxies, README §3).
- **Slices and data samples.**

  | slice | TNG300-1 | FLAMINGO | SHAM $n$ [$(h^{-1}{\rm Mpc})^{-3}$] | data sample, $z_{\rm lens}$ `[REL]` |
  |---|---|---|---|---|
  | $z\approx0.26/0.30$ | 80 ($z$=0.26) | 71 ($z$=0.30) | $10^{-3}$ | BGS, 0.262 |
  | $z\approx0.5$ | 67 | 67 | $5\times10^{-4}$ | LRG bin 1, 0.510 |
  | $z\approx0.75$ | 57 | 62 | $5\times10^{-4}$ | LRG bin 2, 0.706 |
  | $z\approx1.0$ | 50 | 57 | $5\times10^{-4}$ | LRG bins 3, 4: 0.869, 1.008 |

  LRG bin 3 has no nearer slice; the LRG-bins $f_{\rm gas}$ figure uses snapshot 57 for it
  (`configs/lensing/dsigma_lensing/ratio_lrg_bins_v2.1_v2.2.yaml`). SHAM: subhaloes ranked by stellar mass, parent
  FoF mass $\le5\times10^{14}\,M_\odot/h$ (synthesis §III.F); at $5\times10^{-4}$, 4,307 galaxies (TNG300-1) and
  157,910 (FLAMINGO) (`meta_n_galaxies` of the calibration files).
- **Maps.** 2D projected (`yz`), $\sim0.2'$ pixels; all ten pairs of $\{g,e,b,m\}$ and $t$ by recombination; 16
  jackknife regions. $f_b$ from map means, never the header.
- **Filters.** All simulation results here use the **v1 filter (`DSigma`)**; $\Upsilon(R_0=1')$ is the
  cross-check; the Park et al. $Y$ transform and a difference-of-Gaussians kernel were tried and do not beat it
  (D-10, O-02). **The data use the v2 filter (`DSigma_lensing`)**, so the calibration must be redone with it (§9).

---

## 4. The calibration factor

![F1](img/fig1_calibration_C.png)

**F1.** $C^{\rm T}_{\mathcal F}(R)$ for the v1 filter (`DSigma`), Convention T, at the four slices. Solid: baryons,
with the 16-region jackknife band (mostly thinner than the line). Dashed: electrons. Grey: beyond the data's $6'$.
`[F]`

- **$C$ is near 1 and falls with aperture.** At $z\approx0.5$, $C^{\rm T}(1')$ = 1.106–1.167 and
  $C^{\rm T}(6')$ = 0.993–1.028 across the four runs `[F]`. Gate A (transfer viable) passes: cross-run scatter 4.7
  per cent for $\Delta\Sigma$; TNG300-1 against FLAMINGO fiducial 1.3 per cent (README §3, `[R2]`). Uncorrected
  ($C=1$), Route B recovers 0.92–0.98 of the true $x$; Route A 1.39–1.54 `[R2]`.
- **Convention.** The record's headline numbers (1.105, 1.138, 1.166 at $1'$) are Convention C; Convention T
  differs from them by at most 0.0052 over $1'$–$6'$ at any slice `[F]`.
- **Redshift.** At $1'$ from $z\approx0.5$ to 0.75 to 1.0: TNG300-1 1.113 → 1.062 → 1.048, FLAMINGO fiducial 1.106
  → 1.075 → 1.056, but fgas$-8\sigma$ stays at 1.158–1.169 `[F]`. The spread between feedback models does not shrink
  with redshift.
- **Low redshift.** At $z\approx0.26/0.30$, TNG300-1 (1.245) and FLAMINGO fiducial (1.137) differ by 7–9 per cent
  at $1'$; the gap follows the snapshot, not the number density, and is absent for electrons (O-06). The two codes'
  snapshots are at different redshifts (O-22, open).
- **Feedback dependence is real** and is booked as a prior width (D-14): a line $C(x)$ through the FLAMINGO variants
  mispredicts TNG300-1 (O-03).

![F2](img/fig2_Ck_split.png)

**F2.** Left: $C(k)$ of the fiducial SHAM sample, Convention C (the only one stored; Convention T agrees to 1 per
cent over $1\le k\le7.5\,h/$Mpc, `[R3A]`); grey, the $k_{05}$–$k_{95}$ response range of $\Delta\Sigma(1')$.
Right: the split $C_{\mathcal F}=W_{\mathcal F}M_{\mathcal F}$ for $\Delta\Sigma$, Convention T: mediation $M$
(solid), window $W$ (dashed). Top $z\approx0.5$, bottom $z\approx0.26/0.30$. `[F]`, `[R3A]`

- **Mediation genuinely fails, by 4–12 per cent.** Over $\Delta\Sigma(1')$'s range (1.80–7.37 $h$/Mpc at
  $z\approx0.5$), $C(k)$ = 1.035–1.119 `[F]`.
- **The window term is nearly feedback-blind; the mediation term carries the ordering.** At $1'$, $z\approx0.5$,
  Convention T: $W$ = 1.026–1.054 (spread 0.005 across the FLAMINGO variants), $M$ = 1.055–1.108, ordered
  fiducial < Jet < fgas$-8\sigma$ `[F]`; the record's Convention C values are 1.028–1.056 and 1.051–1.104 `[R3A]`.
  By $6'$, $C\to1$ in the strong-feedback runs is partly a cancellation ($W<1$, $M>1$).
- **Low-mass hosts drive it.** Split at the median host mass, the lower half reaches $C(k)$ = 1.2–1.36, the upper
  half $\le1.10$ (O-05, `[R3A]`). This is why mass weighting helps (§6.2).

![F3](img/fig3_backreaction.png)

**F3.** Left: back-reaction $B(k)=P^{\rm hydro}_{mm}/P^{\rm DMO}$ (grey: 0.5–7 $h$/Mpc). Right: the true suppression
$P^{\rm hydro}_{tt}/P^{\rm DMO}$ (solid) and $(f_m+f_bx)^2$ from the 3D $x$ (dashed). $z\approx0.5$, 3D spectra.
`[F]`, `[R3A-S4]`

- **Back-reaction** 0.975–1.018 over $0.5\le k\le7\,h/$Mpc; it enters $S$ one-to-one (D-21). Measured at
  $z\approx0.5$ only (O-14).
- **The difference is the back-reaction:** at $k=5\,h/$Mpc, $S_{\rm true}$ = 0.805–0.892 against $(f_m+f_bx)^2$ =
  0.820–0.895 `[F]`. $(f_m+f_bx)^2$ is $P_{tt}/P_{mm}$ without $B$, and $P_{tt}/P_{mm}$ differs from $S_{\rm true}$ by
  $-1.3$ to $+1.9$ per cent at $k=5$, which is $B$ (left panel; `[R3A-S4]`).
- **Window residual** of mapping $R\to k$: $+0.8$ to $+1.7$ per cent for $\Delta\Sigma$ `[R2]`.

---

## 5. Electrons versus baryons: the decision that shapes the paper

![F4](img/fig4_electrons_baryons.png)

**F4.** The electron-to-baryon step for the v1 filter (`DSigma`): matter-crossed $Y_{bm}/Y_{em}$ (solid, jackknife
band) and galaxy-crossed $Y_{gb}/Y_{ge}$ (dotted). `[F]`, `[R3A]`

- **The step is large and model-dependent at small apertures.** $Y_{bm}/Y_{em}$ at $1'$: 1.16–1.85 ($z\approx0.5$),
  1.35–2.63 ($z\approx0.26/0.30$); at $6'$: 1.03–1.10 and 1.04–1.16 `[F]`. In 3D, the stars carry 86–96 per cent of
  it (README §3).
- **The electron target is noisier across runs:** cross-run scatter of $C$ 0.095 (electrons) against 0.047
  (baryons) (README §3); F1's dashed curves.
- **Gate B (filter and field frozen) is reopened on this** (D-05). $S(x_e)$ is meaningless (README §4).
- **Framings (yours and Uroš's to choose):**
  - **(a)** headline the electron–total cross-correlation, which is what is measured, and reach $S$ through a
    simulation-assisted $e\to b$ step with its run-to-run spread as a stated systematic; strongest at large apertures;
  - **(b)** claim $x_b$ and $S$ directly, owning the model dependence;
  - **(c)** untested idea: since stars dominate the step, add a data-side stellar term (stacked stellar mass around
    the lenses) to reduce the simulation dependence. Would need costing; intracluster light is the obvious gap.

---

## 6. Data and the stellar-mass weighting

### 6.1 The measurement

![F5](img/fig5_data_fgas.png)

**F5.** The measured $f_{\rm gas}$ of the five DESI samples (lensing v2.1 over the unweighted kSZ, i.e. f_gas v2.1;
the v2 filter (`DSigma_lensing`)). Left: observed, beam-convolved. Right: beam-compensated, BGS and LRG bin 1 only.
From the updated release `[REL]`. LRG bin 2 is the full-sky measurement; its SGC kSZ is anomalous, and the paper's
beam-compensated LRG bin 2 uses the NGC only `[REL README]`.

- ACT DR6 × DESI kSZ (6,709 deg$^2$) and HSC Y3 lensing (546 deg$^2$ overlap); 1,633,126 BGS and 218,030–671,923 LRG
  lenses in the kSZ stack `[REL samples.csv]`.
- Beam-compensated $f_{\rm gas}(1')$ = 0.158 ± 0.031 (BGS), 0.155 ± 0.037 (LRG bin 1) `[F]`; detection S/N against
  $f=1$: 31.56 and 24.46 `[LED]`.
- **The beam compensation is itself simulation-based:** $C_{\rm beam}(1')$ = 2.42 (BGS) and 2.59 (LRG bin 1), the
  inverse mean beam factor of six simulations `[REL beam_factors.csv]`. In this paper the beam has to be folded into
  the calibration consistently (O-12, open).
- **Completeness weights:** f_gas v2.1 (neither probe weighted) is the default; v2.2 (both) is not decided. The
  simulations have no fibre incompleteness.

### 6.2 Weighting galaxies by $M_*^{2/3}$

- **Why.** Low-mass galaxies sit in a wide range of haloes and trace matter and gas noisily; weighting towards
  massive galaxies gives a cleaner tracer (weighting explainer §2).
![F6](../../mstar_weighting/img/sim_calibration_C.png)

**F6.** The weighting explainer's figure (`docs/mstar_weighting/README.md` §8.4): $C(k)$ (top), $C_{\mathcal F}(R)$
for $\Delta\Sigma$ (middle) and the window term $W_{\mathcal F}$ (bottom), unweighted (dashed), $M_*^{2/3}$ (solid)
and with the floor (dotted), for the two SHAM densities at $z\approx0.5$ and $z\approx0.26/0.30$. v1 filter
(`DSigma`). `[MW]`

- **Simulations** (F6): $r^{\rm raw}_{gm}$ over $\Delta\Sigma(1')$'s range 0.67–0.71 → 0.79–0.84; $C_{\mathcal F}(1')$ 1.105–1.249 →
  1.046–1.129, entirely through $M_{\mathcal F}$; the feedback ordering survives (FLAMINGO spread 0.061 → 0.078);
  a shuffled-weight control gives no gain `[MW]`.
- **Data: the precision gain is about 20 per cent for BGS and 5–10 per cent for the LRGs** (same objects,
  $M_*^{2/3}$ against unweighted) `[SNR]`, `[TS]`:

  | sample | kSZ SNR | lensing SNR | $f_{\rm gas}$ error per aperture (median) | S/N of the $f_{\rm gas}$ profile |
  |---|---|---|---|---|
  | BGS | ×1.22 | ×1.22 | ×0.80 | ×1.24 |
  | LRG bins 1–4 | ×1.02–1.05 | ×1.01–1.13 | ×0.88–0.93 | ×1.03–1.08 |

  The error column is the pure noise change; the profile S/N also carries the drop of $f_{\rm gas}$ itself (below).
  These use the combined HSC source bins for every sample; the paper's $f_{\rm gas}$ for LRG bins 3–4 uses source
  bin 4 only. No error on these gains was computed.

![F7](img/fig7_weighting_data.png)

**F7.** Weighted over unweighted, same objects: kSZ gain (top), lensing gain (middle) and $f_{\rm gas}$ shift
(bottom). Bands: simulated predictions (v1 filter, `DSigma`); data: v2 filter (`DSigma_lensing`). From
DESIxHSC-Lensing `figures/2026-12/12-04/mstarweight_lensing/` `[LW]`.

- **Weighting does not raise $f_{\rm gas}$ in the data:** shift 0.987 ± 0.062 (BGS) and 0.951 ± 0.018 (LRG bins
  1–4 combined); the simulations predicted +5 to +9 per cent at $1'$ ($z\approx0.5$) `[LW]`. The lensing gains as
  much as the kSZ, or more.
- **This is a test of $C$, not just a curiosity.** $x^{\rm T}_{\mathcal F}$ is a property of the fields and cannot
  depend on galaxy weights, so in the simulations $C$ falls exactly as much as the ratio rises. Applying the simulated
  $C$ to weighted and unweighted data gives $x$ about 10 per cent apart in LRG bin 1 (simulated shift 1.039 over
  $1'$–$6'$ against 0.941 ± 0.032 measured, `[LW]` §4). It is the data-side version of O-05.
- **Not physics yet.** Untested candidates `[LW]` §4: the weighted BGS sits at higher redshift (+0.021), so the
  filter matching is off by ~8 per cent in radius; scatter in the CIGALE masses (which can only pull the prediction
  towards 1, not below it: my reasoning, unchecked); the kSZ estimator's $\sigma_w/r_V$ normalisation under
  weighting; the v1 against v2 filter; SHAM against DESI selection.

---

## 7. Results (to come)

- **Inputs still to make:** $C^{\rm T}_{\mathcal F}$ (and the $e\to b$ step) with the v2 filter (`DSigma_lensing`)
  and the data's beam, at each sample's redshift, unweighted and $M_*^{2/3}$-weighted, with jackknife errors.
- **The chain:** $f_{\rm gas}$ → $x^{\rm T}_{\mathcal F}(R)$ per sample → $S$ at the filter's effective $k$
  ($\Delta\Sigma(1')$ responds at 1.8–7.4 $h$/Mpc at $z\approx0.5$ `[MW]`) via §2.1, compared with the four runs'
  $S(k)$ (F3).
- **[RESULT: F8, $x^{\rm T}_{\mathcal F}(R)$ for five samples with the simulations]**
- **[RESULT: F9, $S(k_{\rm eff})$ against the simulations and the literature]**
- **Error budget (not computed):**

  | term | status |
  |---|---|
  | statistical (kSZ bootstrap + lensing jackknife) | in the release covariances `[REL]` |
  | $C$: cross-run spread | measured, v1 filter only |
  | $C$: jackknife | measured, $\le0.009$ at $1'$ `[F]` |
  | $e\to b$ step | measured, v1 filter; large at $1'$ (§5) |
  | back-reaction | $z\approx0.5$ only (O-14) |
  | window residual $R\to k$ | +0.8 to +1.7 per cent (`DSigma`) `[R2]` |
  | beam | open (O-12) |
  | velocity reconstruction $r_V$ | open (O-16) |

---

## 8. Systematics and limitations

- **Two code families, four runs:** a scatter from four runs carries ~41 per cent relative uncertainty (D-18); a
  third family is open (O-11).
- **Selection:** SHAM top-$N$ by stellar mass against DESI colour-selected samples; no fibre incompleteness in the
  simulations.
- **Snapshot mismatch at low redshift** (O-22); back-reaction at $z\approx0.5$ only (O-14).
- **Observational:** beam (O-12), sky projection and redshift evolution across a lens bin (O-13), velocity
  reconstruction (O-16), the different footprints of the two probes (ACT ∩ DESI against ACT ∩ DESI ∩ HSC).
- **Convention T** for Route B awaits Uroš's confirmation (O-19).

---

## 9. Open decisions and work, in order

**Decisions (yours, with Uroš where marked):**
1. Electrons or baryons as the headline (§5; D-05) **(Uroš)**.
2. Convention T for Route B (O-19) **(Uroš)**.
3. Completeness weights: f_gas v2.1 or v2.2.
4. Whether the weighting is in the main text or an appendix; the two open points of the mass-weighted record
   (closure clause, host-mass definition) `[MW]` §6.

**Work:**
1. $C$ with the v2 filter and beam at the data redshifts, unweighted and weighted, with jackknife errors. Removes the
   filter mismatch from §6.2 and gives the paper's central table.
2. The error budget of §7.
3. The weighting tension: BGS redshift matching, the velocity normalisation, the $M_*$-scatter test.
4. A record entry for the $z\approx0.75$ and $1.0$ work (README §5 says it has none).

---

## Appendix A: where everything is

| key | file |
|---|---|
| `[F]` | `figures/2026-12/12-06/paper_outline/paper_outline_figures.txt` (git-ignored; rerun `scripts/cross_corr/plot_paper_outline.py` to regenerate) |
| `[SNR]` | `figures/2026-12/12-06/paper_outline/snr_by_weighting.txt`, from `scratch/snr_by_weighting.py` (both git-ignored) |
| `[R2]` | `docs/cross_corr/records/tasks_7_to_10_record.md` |
| `[R3A]`, `[R3A-S4]` | `docs/cross_corr/records/round3a_record.md`; `data/cross_corr_C/round3a/stage4_backreaction.txt` |
| `[MW]` | `docs/cross_corr/records/mstar_weighted_record.md`; explainer `docs/mstar_weighting/README.md` |
| `[LW]` | DESIxHSC-Lensing `docs/lensing_mstarweight.md` |
| `[TS]` | ThumbStack_kSZ `docs/mstar_weighted_ksz.md` |
| `[REL]` | DESIxHSC-Lensing `zenodo_record_version2/` (`measurements_*.csv`, `samples.csv`, `beam_factors.csv`, `README.md`) |
| `[LED]` | DESIxHSC-Lensing `docs/paper_numbers_ledger.md` |
| O-*, D-* | `docs/cross_corr/open-items.md`, `docs/cross_corr/decisions.md` |
| derivations | `docs/cross_corr/mathematical_formalism.md`; narrative `programme_synthesis.md` |
| simulation products | `data/cross_corr_C/calibration_*.npz` (F1), `data/cross_corr_C/round3a/` (F2–F4) |
