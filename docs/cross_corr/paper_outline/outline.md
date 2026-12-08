# The baryon–matter cross-correlation from kSZ-to-lensing ratios: paper outline

*Draft outline, 2026-12-06, written for R. H. Liu to read before drafting; updated 2026-12-08 so that every
filtered quantity uses the v2 filter (`DSigma_lensing`), as the data do. Not a record and not a decision: numbers
are quoted as of 2026-12-08 from the files named in square brackets (key in Appendix A), and anything marked
**[RESULT]** or **[CITE: …]** does not exist yet. The main open choices are in §5 and §9. The
cross-correlation programme's own vocabulary (routes, conventions, gates, D- and O- codes) is explained where it
first appears and collected in Appendix B. Pointers in parentheses name where a number or derivation lives:
"README" is `docs/cross_corr/README.md`, "formalism" is `mathematical_formalism.md`, "synthesis" is
`programme_synthesis.md` and the "weighting explainer" is `docs/mstar_weighting/README.md`. None is needed to
follow the text.*

Figures F1–F7 are made by `scripts/cross_corr/plot_paper_outline.py` (plotting only, from stored products; run from
`scripts/`), which checks each against a number in a record and writes the plotted values to `[F]`.

---

## The argument in six steps

1. **The target** is the baryonic suppression of the matter power spectrum, $S(k)$: the total-matter spectrum of a
   universe with baryonic physics over that of a gravity-only one.
2. **$S$ is set by one two-point function,** the baryon–matter cross-spectrum in units of the matter spectrum,
   $x = P_{bm}/P_{mm}$: how well the baryons trace the matter, scale by scale. This is an identity plus two small,
   measured corrections (§2.1).
3. **A kSZ stack over a lensing stack of the same galaxies is nearly $x$.** The kSZ stack is a galaxy–gas
   cross-correlation and the lensing a galaxy–matter one. In their ratio, the $f_{\rm gas}$ of arXiv:2609.22466,
   the galaxies' bias cancels (§2.2, §2.7). Strictly it is nearly $x^{\rm T}$, the same ratio taken against the
   total matter instead of the dark matter (§2.1).
4. **"Nearly" is one factor, $C$, measured in simulations.** $C=1$ exactly if the galaxies are connected to the gas
   only through the matter field ("mediation", §2.3). In four runs at $z\approx0.5$, $C$ = 1.12–1.16 at $1'$ and
   0.99–1.03 at $6'$ (§4), and weighting the galaxies by $M_*^{2/3}$ brings it closer to 1 (§6.2).
5. **The kSZ sees electrons; $S$ needs all baryons.** The step between them is a second simulation input, large and
   model-dependent at small apertures. How to present it is the main open decision (§5).
6. **Applied to DESI** (BGS and four LRG bins), this gives $x$ per aperture and $S$ at the wavenumbers each aperture
   probes (§7). Not done yet. The simulation factors now exist for the data's filter, without the beam, so they
   apply to the beam-compensated $f_{\rm gas}$ of BGS and LRG bin 1 (§6.1, §9).

---

## Abstract (draft)

Baryonic feedback suppresses the matter power spectrum, by 11–20 per cent at $k=5\,h\,{\rm Mpc}^{-1}$ in the runs
used here (F3), and the suppression is set at leading order by how well the baryons trace the matter,
$x = P_{bm}/P_{mm}$. We show that the ratio of a velocity-weighted kSZ stack to the galaxy–galaxy lensing of the
same galaxies, the $f_{\rm gas}$ measured in arXiv:2609.22466, measures a filtered $x$ up to one
simulation-calibrated factor $C$, which is exactly 1 when the galaxies' correlation with the gas runs through the
matter field. In TNG300-1 and three FLAMINGO feedback variants at $0.5\le z\le1$, $C$ = 1.07–1.18 at $1'$ and
0.99–1.03 at $6'$, with a 4–5 per cent spread between runs (8 per cent at $z\approx0.3$); a 6 per cent error on $C$
is 1.9 per cent on the suppression. We split $C-1$ into a filter-window term and a genuine mediation failure, and
show that weighting galaxies by $M_*^{2/3}$ halves the latter. Applied to DESI BGS and four LRG bins: **[RESULT:
$x^{\rm T}_{\mathcal F}(R)$ and $S(k)$]**.

*Note on the draft abstract: "one factor $C$" takes the baryon framing of §5 for granted. The
electron-to-baryon step and the beam are simulation inputs too (§5, §6.1), and the abstract does not say so.*

---

## 1. Introduction

- **Problem.** Baryonic suppression of $P(k)$ is the leading astrophysical systematic of weak-lensing cosmology;
  hydrodynamic codes disagree on its size because they disagree on feedback
  **[CITE: reviews and code comparisons]**.
- **Existing handles.** X-ray and tSZ gas fractions, and kSZ profiles fitted with baryonification or halo models
  **[CITE: …]**. All go through a profile model: a gas profile is fitted to the data, and a halo model or
  baryonification turns it into a power spectrum.
- **This paper.** The suppression is controlled by one two-point function, the baryon–matter cross-spectrum (step 2
  above), and the kSZ-to-lensing ratio is itself, up to one near-unity factor, a filtered version of it. No profile
  fit, no halo model, no theory $P(k)$.
- **What the simulations supply.** The factor $C$, the electron-to-baryon step (§5) and a per-cent back-reaction
  term (§2.1). $C$ and the step multiply $x$, so their errors reach the suppression multiplied by roughly
  $2f_b$ (§2.6). That is why a simulation calibration is tolerable here.
- **Companion.** The $f_{\rm gas}$ paper (arXiv:2609.22466, updated release `[REL]`) measures the ratio; this paper
  turns it into $x$ and $S(k)$.
- **Plan.** §2 formalism, §3 simulations, §4 the calibration, §5 electrons vs baryons, §6 data and stellar-mass
  weighting, §7 results, §8 systematics.

---

## 2. Formalism

Everything here is derived in `mathematical_formalism.md` ("formalism"); this section is meant to be readable
without it. One trap: **$m$ is the dark matter only**, never the total matter, which is $t$. The data reach the
total-matter quantities (superscript T), and those are what the paper uses.

**Notation.**

| symbol | meaning |
|---|---|
| $g, e, b, m, t$ | the five fields: galaxies; ionized gas (the electrons the kSZ sees); all baryons (gas, stars, black holes); dark matter, defined as total minus baryons (the records call it "CDM"); total matter (what lensing sees) |
| $\delta_\alpha$ | overdensity of field $\alpha$, each normalised by its own mean density |
| $f_b$, $f_m$ | the mean mass fractions of baryons and dark matter in the box, $f_m = 1-f_b$, $f_b\approx0.157$; hence $\delta_t = f_m\delta_m + f_b\delta_b$ exactly |
| $P_{\alpha\beta}(k)$ | cross-power spectrum of $\delta_\alpha$ and $\delta_\beta$ (the auto-spectrum if $\alpha=\beta$), all in the same hydrodynamic run |
| $P^{\rm DMO}(k)$ | matter power spectrum of the matching gravity-only (dark-matter-only) run |
| $r_{bm}(k)$ | $P_{bm}/\sqrt{P_{bb}P_{mm}}$, the correlation coefficient of baryons and dark matter |
| $\mathcal F$, $R$ | a filter and its aperture. Throughout, in the simulations and in the data, the filter is the v2 filter (`DSigma_lensing`): the local $\Delta\Sigma$ (the mean inside a radius minus the value at that radius) averaged over the lensing bin whose geometric mean is $R$. It is written $\Delta\Sigma(R)$ (§3) |
| $Y_{\alpha\beta}(R)$ | "filtered amplitude": filter the map of $\delta_\alpha$ at aperture $R$, multiply by the map of $\delta_\beta$, average over the map. For $\alpha=g$ this is exactly the stack of the filtered $\beta$ map on the galaxies, so $Y_{ge}$ is the kSZ stack and $Y_{gt}$ the lensing $\Delta\Sigma$, each in units of its field's mean |
| $d\mu_R$ | $(k\,dk/2\pi)\,\hat K_R(k)$, with $\hat K_R$ the filter's kernel in Fourier space ($\hat W_R$ in the formalism): the weight the filter gives each wavenumber. Then $Y_{\alpha\beta}(R)=\int d\mu_R\,P_{\alpha\beta}$. It changes sign with $k$ for any compensated filter |
| $x(k)$, $x_{\mathcal F}(R)$ | $P_{bm}/P_{mm}$, one value per wavenumber; and $Y_{bm}/Y_{mm}$, one value per aperture, which is what a stack can deliver (§2.5 relates them) |
| superscript T | the same quantity with the dark matter $m$ replaced by the total matter $t$: $x^{\rm T}=P_{bt}/P_{tt}$, $x^{\rm T}_{\mathcal F}=Y_{bt}/Y_{tt}$ |

The spectra inside $Y$ are those of the projected maps; for a box projected along its full depth $L$ they are the 3D
spectra divided by $L$ (formalism §3.2), so ratios such as $x$ are unchanged.

**2.1 The suppression is set by $x$.** Lensing cosmology needs
$S(k)\equiv P^{\rm hydro}_{tt}/P^{\rm DMO}$. Write it as two factors:
$$
S(k) = B(k)\,\frac{P_{tt}}{P_{mm}},\qquad B(k)\equiv\frac{P_{mm}}{P^{\rm DMO}} .
$$

- $P_{tt}/P_{mm}$ compares the total matter with the dark matter *inside the hydrodynamic run*. Squaring
  $\delta_t = f_m\delta_m + f_b\delta_b$ gives
  $$
  \frac{P_{tt}}{P_{mm}} = (f_m+f_bx)^2 + f_b^2(1-r_{bm}^2)\frac{P_{bb}}{P_{mm}},\qquad x=\frac{P_{bm}}{P_{mm}} .
  $$
  If the baryons traced the dark matter, $x=1$ and the ratio is 1; feedback spreads the gas and lowers $x$ (the
  filtered $x^{\rm T}$ is 0.48–0.70 at $1'$ and 0.81–0.97 at $6'$ in the four runs at $z\approx0.5$, `[DL]`). The
  second term is the part of the baryon field uncorrelated with the dark matter; it is at worst $2.9\times10^{-3}$
  in the runs (synthesis §III.E) and is dropped.
- $B(k)$ is the **back-reaction**: how much the dark matter itself has moved in response to the baryons, relative
  to the gravity-only run. It is 0.975–1.018 in the runs (F3) and comes from simulations. This is the only place
  a gravity-only run enters.

**The total-matter version.** Lensing measures the total matter, not the dark matter, so the ratio the data can
reach is $x^{\rm T}=P_{bt}/P_{tt}$. With the small term dropped,
$x^{\rm T}=x/(f_m+f_bx)$, so $(f_m+f_bx)^2=f_m^2/(1-f_bx^{\rm T})^2$ and (formalism Eq. 61)
$$
S = B\,\frac{f_m^2}{(1-f_bx^{\rm T})^2} ,
$$
with no theory spectrum. The records call the dark-matter version **Convention C** and the total-matter version
**Convention T**. This paper uses Convention T; a few stored products exist only in Convention C, and the captions
say so (the calibration factor differs between the two by at most 0.0077, Appendix B). The letter C in
"Convention C", and in "Gate C" of Appendix B, has nothing to do with the calibration factor $C$ of §2.2.

Both relations also hold for the filtered amplitudes, aperture by aperture, with $x\to x_{\mathcal F}$ and
$x^{\rm T}\to x^{\rm T}_{\mathcal F}$. The lossy step is assigning an aperture to a wavenumber (§2.5).

**2.2 Getting $x$ from the kSZ-to-lensing ratio ("Route B").** $x^{\rm T}_{\mathcal F}=Y_{bt}/Y_{tt}$ involves two
field–field amplitudes that cannot be observed. What can be observed are galaxy-crossed amplitudes: the kSZ stack
($Y_{gb}$, once electrons are converted to baryons, §5) and the lensing ($Y_{gt}$). Multiply and divide:
$$
x^{\rm T}_{\mathcal F} = C^{\rm T}_{\mathcal F}\,\frac{Y_{gb}}{Y_{gt}},\qquad
C^{\rm T}_{\mathcal F}\equiv\frac{Y_{bt}\,Y_{gt}}{Y_{tt}\,Y_{gb}} .
$$
This is an identity; its content is that the **calibration factor** $C$, which only simulations can give, turns out
close to 1 and stable (§4). The galaxy bias cancels in $Y_{gb}/Y_{gt}$ because both carry one power of the galaxy
field; no auto-correlation ($Y_{bb}$, $Y_{gg}$) appears, and every normalisation cancels in $C$. Below, $C$ without
decoration means this filtered, Convention T factor for baryons; $C(k)$ is its per-wavenumber version (§2.3),
and $C_e$ the same factor with the baryons $b$ replaced by the electrons $e$ (the dashed curves of F1).

"Route B" is the programme's name for this kSZ-plus-lensing route. Route A replaces the lensing with galaxy
clustering and a theory matter spectrum, $x=\frac{r_{bm}}{r_{gb}}\,Y_{gb}/\sqrt{Y_{gg}Y_{mm}}$; it needs $Y_{gg}$ at
arcminute scales and is deferred.

**2.3 When $C=1$: mediation.** (This subsection and the next are written with $m$; their Convention T versions
replace $m$ by $t$ throughout.) Per wavenumber, $C(k)=P_{bm}P_{gm}/(P_{mm}P_{gb})$. Split the baryon field into the
part that follows the matter and a remainder, $\delta_b = x(k)\,\delta_m + \epsilon$; by the definition of $x$,
$\epsilon$ is uncorrelated with $\delta_m$. **Mediation** is the assumption that $\epsilon$ is also uncorrelated
with the galaxies: once the matter field around a galaxy is known, the galaxy's position says nothing more about
the gas. Then $P_{gb} = x\,P_{gm}$ and $C(k)=1$ at every $k$, for any $x(k)$, however strong the feedback. So
$C-1$ measures the galaxy–gas connection that the matter does not carry, for instance the stacked galaxies' own AGN
history; $C>1$ means the gas around them is more depleted than the matter field predicts. (The records write the
transfer $x(k)$ as $\eta(k)$ in this role.)

**2.4 Two reasons a filtered $C$ differs from 1.** The measured $C_{\mathcal F}(R)$ is a ratio of amplitudes that
are each already averaged over the filter's range of $k$, and a ratio of averages is not the average of the ratios.
Let $Y^{\rm med}_{gb}\equiv\int d\mu_R\,P_{bm}P_{gm}/P_{mm}$ be the galaxy–baryon amplitude that exact mediation
would give. Then, exactly,
$$
C_{\mathcal F} = \underbrace{\frac{Y_{bm}Y_{gm}}{Y_{mm}Y^{\rm med}_{gb}}}_{W_{\mathcal F}}\;
\underbrace{\frac{Y^{\rm med}_{gb}}{Y_{gb}}}_{M_{\mathcal F}} .
$$

- $W_{\mathcal F}$, the **window term**, differs from 1 only because $x(k)$ and the galaxy bias $P_{gm}/P_{mm}$
  both vary across the wavenumbers the filter averages over. It is present even under exact mediation.
- $M_{\mathcal F}$, the **mediation term** (not a mass), is the real failure of mediation: $M\equiv1$ when
  $C(k)\equiv1$.

**2.5 From an aperture to a wavenumber.** $x_{\mathcal F}(R)$ is $x(k)$ averaged over the filter's window,
$x_{\mathcal F}=\int d\mu_R\,P_{mm}\,x\,/\int d\mu_R\,P_{mm}$. Because the weight changes sign, the wavenumbers
an aperture probes are defined on its running integral from 0 up to $k$: the **response range** $k_{05}$–$k_{95}$
is where that passes from 5 to 95 per cent of its total, and the **effective wavenumber** $k_{\rm eff}$ ($k_{50}$
in the records) is where it reaches half. For $\Delta\Sigma(1')$ at $z\approx0.5$ the response range is
2.1–9.1 $h\,{\rm Mpc}^{-1}$ with $k_{\rm eff}=5.7$, and for $\Delta\Sigma(6')$ it is 0.4–1.6 with
$k_{\rm eff}=1.1$. Reading $x_{\mathcal F}(R)$ as $x(k_{\rm eff})$ leaves a **window residual** of $+0.6$ to
$+1.4$ per cent at $z\approx0.5$ `[DL]`.

**2.6 The $f_b$ lever.** $\delta S/S = 2f_b\,\delta x^{\rm T}/(1-f_bx^{\rm T})\approx0.37\,\delta x^{\rm T}$,
with $\delta x^{\rm T}$ an absolute error; a fractional error on $C$ is the same fractional error on $x^{\rm T}$.
The programme's rule of thumb is that 6 per cent on $C$ is 1.9 per cent on $S$, and 20 per cent is 6 per cent
(formalism §9.7, which evaluates it with the dark-matter-version coefficient $2f_b/(f_m+f_bx)\approx0.31$ at
$x\approx1$). Baryons are a sixth of the matter, so an error on how they cluster is diluted in the total. This is
why a simulation calibration is tolerable.

**2.7 What the data measure.** The $f_{\rm gas}$ paper defines
$f_{\rm gas}(R)=\Delta\Sigma_{\rm kSZ}/(\alpha_{\rm conv}\,\Delta\Sigma_{\rm lens})$, where $\alpha_{\rm conv}$
converts the lensing mass profile into the kSZ signal it would give if a fraction $\Omega_b/\Omega_m$ of that mass
were fully ionized gas `[REL README]`. So $f_{\rm gas}=1$ means gas at the cosmic fraction. In the notation above
the kSZ stack is $Y_{ge}$ times the mean electron density and the lensing is $Y_{gt}$ times the mean matter
density, so
$$
f_{\rm gas}(R) = w_e\,\frac{Y_{ge}}{Y_{gt}},\qquad w_e\equiv\frac{\bar\rho_e}{\bar\rho_b} ,
$$
with $w_e$ the ionized share of the baryon mass (0.909–0.955 in the runs at $z\approx0.5$, `[R3A-S4]`). This holds
for the beam-compensated $f_{\rm gas}$ in the v2 filter (`DSigma_lensing`), and takes the kSZ estimator's velocity
normalisation as exact: the stack is weighted by the reconstructed velocities and divided by $r_V$, their
correlation with the true ones (§8). *This line was derived for this outline from the two definitions (Claude,
2026-12-06); it is not in a record, and the electron-per-mass convention ($\mu_e$) of the two sides should be
checked before it enters the draft.* **The data give electrons ($Y_{ge}$); §2.1–2.2 need baryons ($Y_{gb}$).**
That gap is §5.

---

## 3. Simulations, samples and filters

- **Runs.** TNG300-1, and three FLAMINGO L1_m9 runs: the fiducial, fgas−8σ (cluster gas fractions calibrated
  8σ below the observed ones; the strongest feedback here) and Jet_fgas−4σ (jet-mode AGN feedback, gas fractions
  4σ low). Two code families. SIMBA and Illustris-1 were dropped: their boxes give too few galaxies (README §3).
- **Galaxies.** Subhalo abundance matching (SHAM): the sample is the $N$ subhaloes of highest stellar mass, with
  $N$ set by a target number density $n$, after removing those whose parent FoF halo is above
  $5\times10^{14}\,M_\odot/h$ (synthesis §III.F). At $n=5\times10^{-4}$ this is 4,307 galaxies in TNG300-1 and
  157,910 in FLAMINGO (`meta_n_galaxies` of the calibration files).
- **Slices and data samples.** Each DESI sample is matched to the nearest available snapshot ("slice"):

  | slice | TNG300-1 | FLAMINGO | SHAM $n$ [$(h^{-1}{\rm Mpc})^{-3}$] | data sample, $z_{\rm lens}$ `[REL]` |
  |---|---|---|---|---|
  | $z\approx0.26/0.30$ | 80 ($z$=0.26) | 71 ($z$=0.30) | $10^{-3}$ | BGS, 0.262 |
  | $z\approx0.5$ | 67 | 67 | $5\times10^{-4}$ | LRG bin 1, 0.510 |
  | $z\approx0.75$ | 57 | 62 | $5\times10^{-4}$ | LRG bin 2, 0.706 |
  | $z\approx1.0$ | 50 | 57 | $5\times10^{-4}$ | LRG bins 3, 4: 0.869, 1.008 |

  LRG bin 3 ($z$ = 0.869) lies between the last two slices and is placed with $z\approx1.0$, as in the LRG-bins
  $f_{\rm gas}$ figure, which uses FLAMINGO snapshot 57 for it
  (`configs/lensing/dsigma_lensing/ratio_lrg_bins_v2.1_v2.2.yaml`). For the tests of §4 and §6.2, the
  $z\approx0.26/0.30$ and $z\approx0.5$ slices were also run at each other's density.
- **Maps and amplitudes.** Each field is projected along one axis (the `yz` projection) onto $\sim0.2'$ pixels. All
  ten pairs of $g$, $e$, $b$, $m$ are measured as $Y_{\alpha\beta}(R)$; the total-matter amplitudes follow exactly
  from $\delta_t = f_m\delta_m + f_b\delta_b$ (for example $Y_{gt}=f_mY_{gm}+f_bY_{gb}$). Errors are from 16
  jackknife regions of the map, with every ratio formed per jackknife realization. $f_b$ is taken from the map
  means, never the header.
- **Filter.** Every filtered quantity here, simulated or measured, uses the **v2 filter (`DSigma_lensing`)**,
  written $\Delta\Sigma(R)$: the area-weighted mean of the local $\Delta\Sigma$ over the lensing bin whose geometric
  mean is $R$. The nine apertures are the data's, $1'$–$6'$, and the bin edges run from $0.74'$ to $6.34'$, as in
  the lensing measurement. Three choices go with it (D-24, yours of 2026-12-08):
  - no beam in the simulated amplitudes, since they are for the beam-compensated $f_{\rm gas}$ (§6.1);
  - no 0.25′ stamps, which the measurement applies to the beamed kSZ only and which the beam compensation absorbs;
  - the kernel sits on the pixel that holds each galaxy, where the production stacks use its exact position.
    Checked against the production stacker on TNG300-1: the ratios that enter $C$ differ by at most 0.18 per cent,
    a third of the jackknife error `[DL]`.

  Side studies made before the filter changed ($\Upsilon$, the Park et al. transform, a difference-of-Gaussians
  kernel; D-10, O-02) were not repeated.

---

## 4. The calibration factor

![F1](img/fig1_calibration_C.png)

**F1.** $C^{\rm T}_{\mathcal F}(R)$, Convention T, at the four slices. Solid: baryons, with the 16-region jackknife
band (mostly thinner than the line). Dashed: electrons. `[F]`

- **$C$ is near 1, and from $z\approx0.5$ upwards it reaches 1 by $6'$.** At $z\approx0.5$, $C(1')$ = 1.121–1.164
  and $C(6')$ = 0.994–1.031 across the four runs `[F]`. Setting $C=1$ would recover 0.91–0.97 of the true $x$,
  averaged over the apertures `[DL]`.
- **The four runs scatter by a few per cent; the two codes agree less well at the smallest aperture.** The
  programme's criterion for one fixed calibration ("Gate A": cross-run scatter of $C$ below about 10 per cent) is
  met at every slice: 4.7 per cent at $z\approx0.5$, 4.6 and 4.4 at $z\approx0.75$ and $1.0$, 8.1 at
  $z\approx0.26/0.30$. The two codes at fiducial feedback (TNG300-1, FLAMINGO fiducial) differ by 4.1 per cent at
  $1'$ at $z\approx0.5$ and by 1.2 per cent or less from $1.6'$ outwards; at $z\approx0.75$ and $1.0$ they agree to
  1.1 and 1.0 per cent at every aperture `[DL]`. Gate A was passed (D-18) before the filter changed; whether its
  verdict stands as stated is yours to decide (§9).
- **Redshift.** At $1'$ from $z\approx0.5$ to 0.75 to 1.0: TNG300-1 1.164 → 1.096 → 1.074, FLAMINGO fiducial 1.121
  → 1.101 → 1.082 and Jet 1.148 → 1.132 → 1.122, while fgas−8σ rises, 1.155 → 1.178 → 1.183 `[F]`. The spread
  between feedback models does not shrink with redshift.
- **Low redshift.** At $z\approx0.26/0.30$, TNG300-1 (1.254) and FLAMINGO fiducial (1.105) differ by 13 per cent
  at $1'$ and 5 per cent at $1.6'$, and by less than 2 per cent beyond. The gap belongs to the slice, not to the
  galaxy sample: with the other SHAM density it is 10 per cent at $1'$ there, against 4 per cent at $z\approx0.5$
  with either density (the unweighted curves of F6). For electrons it is 4 per cent `[DL]`. The FLAMINGO curves
  are not monotonic at this redshift: they peak near $1.6'$–$3'$, and the strong-feedback runs are still at
  1.07–1.10 at $6'$. Two things are unchecked: the two codes' snapshots are at different redshifts, 0.26 against
  0.30 (O-22), and the $1'$ aperture here responds out to $14\,h\,{\rm Mpc}^{-1}$, where the runs' resolution may
  matter.
- **$C$ depends on the feedback model, and no simple rule removes that.** A straight line $C(x)$ through the three
  FLAMINGO variants mispredicted TNG300-1 when this was tested (O-03; before the filter changed, not repeated). So
  the spread between runs is carried as an uncertainty on $C$ (a prior width, D-14) rather than corrected.
![F2](img/fig2_Ck_split.png)

**F2.** Left: $C(k)$ of the fiducial SHAM sample (the slice table's density), Convention C (it does not depend on
the filter; Convention T agrees to 1 per cent over $1\le k\le7.5\,h\,{\rm Mpc}^{-1}$, `[R3A]`); grey, the
$k_{05}$–$k_{95}$ response range of $\Delta\Sigma(1')$. Right: the split
$C_{\mathcal F}=W_{\mathcal F}M_{\mathcal F}$, Convention T: mediation $M$ (solid), window $W$ (dashed). Top
$z\approx0.5$, bottom $z\approx0.26/0.30$. `[F]`, `[DL]`

- **Mediation genuinely fails, by 4–15 per cent.** Over the response range of $\Delta\Sigma(1')$ (2.11–9.14
  $h\,{\rm Mpc}^{-1}$ at $z\approx0.5$), $C(k)$ = 1.042–1.148 `[F]`: the gas around the stacked galaxies is more
  depleted than the matter around them predicts.
- **The window term is nearly feedback-blind; the mediation term carries the ordering.** At $1'$, $z\approx0.5$:
  $W$ = 1.044–1.057 (spread 0.010 across the FLAMINGO variants), $M$ = 1.061–1.115, ordered
  fiducial < Jet < fgas−8σ `[F]`. By $6'$, $C\to1$ in the strong-feedback runs is partly a cancellation ($W<1$,
  $M>1$). At $z\approx0.26/0.30$ the window term differs more between runs (1.026–1.079 at $1'$).
- **Low-mass hosts drive it.** Mediation would give $C(k)=1$ for any galaxy sample, so two halves of one sample
  test it (O-05). Split at the median host-halo mass, the lower half reaches $C(k)$ = 1.2–1.36 and the upper half
  stays $\le1.10$ `[R3A]` (a statement about $C(k)$, so it does not depend on the filter). This is why weighting
  towards massive galaxies helps (§6.2).
![F3](img/fig3_backreaction.png)

**F3.** Left: back-reaction $B(k)=P^{\rm hydro}_{mm}/P^{\rm DMO}$ (grey: 0.5–7 $h\,{\rm Mpc}^{-1}$). Right: the true
suppression $P^{\rm hydro}_{tt}/P^{\rm DMO}$ (solid) and $(f_m+f_bx)^2$ from the 3D $x$ (dashed). $z\approx0.5$, 3D
spectra. `[F]`, `[R3A-S4]`

- **Back-reaction** 0.975–1.018 over $0.5\le k\le7\,h\,{\rm Mpc}^{-1}$. It multiplies $S$ directly, with no $f_b$
  dilution, so it is measured rather than set to 1 (D-21). Measured at $z\approx0.5$ only (O-14).
- **The dashed and solid curves differ by the back-reaction:** at $k=5\,h\,{\rm Mpc}^{-1}$, $S_{\rm true}$ =
  0.805–0.892 against $(f_m+f_bx)^2$ = 0.820–0.895 `[F]`. $(f_m+f_bx)^2$ is $P_{tt}/P_{mm}$ without $B$, and
  $P_{tt}/P_{mm}$ differs from $S_{\rm true}$ by $-1.3$ to $+1.9$ per cent at $k=5$, which is $B$ (left panel;
  `[R3A-S4]`).
- **Window residual** of mapping $R\to k$ (§2.5): $+0.6$ to $+1.4$ per cent at $z\approx0.5$ `[DL]`.
- **Reach.** The $1'$ aperture responds up to $9\,h\,{\rm Mpc}^{-1}$ at $z\approx0.5$, beyond the range over
  which the back-reaction is quoted here.

---

## 5. Electrons versus baryons: the decision that shapes the paper

**The problem.** The kSZ measures $Y_{ge}$, the galaxies crossed with the ionized gas. The suppression formula of
§2.1 comes from $\delta_t = f_m\delta_m + f_b\delta_b$, which needs a field that, with the dark matter, adds up to
the total. Electrons leave out the stars, the black holes and the neutral gas, so putting an electron $x_e$ into the
formula gives a number with no meaning (README §4). An electron-to-baryon step is needed whichever way the paper is
framed; it can be written in two equivalent ways,
$$
x^{\rm T}_{\mathcal F} \;=\; C^{\rm T}_{b}\,\frac{Y_{gb}}{Y_{ge}}\;\frac{Y_{ge}}{Y_{gt}}
\;=\; C^{\rm T}_{e}\,\frac{Y_{bt}}{Y_{et}}\;\frac{Y_{ge}}{Y_{gt}} ,
$$
with $C^{\rm T}_e$ the electron calibration factor of §2.2: the baryon $C$ goes with the *galaxy-crossed* step
$Y_{gb}/Y_{ge}$, the electron $C$ with the *matter-crossed* step $Y_{bt}/Y_{et}$. In both, the simulation factor
multiplying the measured $Y_{ge}/Y_{gt}$ is $Y_{bt}Y_{gt}/(Y_{tt}Y_{ge})$; the difference is which intermediate
quantity gets reported.

![F4](img/fig4_electrons_baryons.png)

**F4.** The electron-to-baryon step: matter-crossed $Y_{bm}/Y_{em}$ (solid, jackknife band) and galaxy-crossed
$Y_{gb}/Y_{ge}$ (dotted). `[F]`, `[DL]`. The solid curves are crossed with the dark matter; the total-matter
version $Y_{bt}/Y_{et}$ that Route B strictly needs is within 2 per cent of them at every aperture `[DL]`.

- **The step is large and model-dependent at small apertures.** $Y_{bm}/Y_{em}$ at $1'$: 1.22–2.16 ($z\approx0.5$),
  1.50–3.21 ($z\approx0.26/0.30$); at $6'$: 1.03–1.11 and 1.04–1.17 `[F]`. The galaxy-crossed step is larger
  still at $1'$, 1.32–2.89 and 1.94–5.05. In 3D, the stars carry 86–96 per cent of the step (README §3): stars sit
  at halo centres, where feedback has removed gas.
- **The electron target is noisier across runs:** cross-run scatter of $C$ 0.094 (electrons) against 0.047
  (baryons) at $z\approx0.5$ `[DL]`; F1's dashed curves.
- **Status in the programme.** Its second checkpoint ("Gate B": the filter and the target field are frozen) was
  first passed with electrons as the target, then reopened when the electron target proved twice as scattered
  across runs (D-05). The evidence leans towards baryons; nothing is decided.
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

- ACT DR6 × DESI kSZ (6,709 ${\rm deg}^2$) and HSC Y3 lensing (546 ${\rm deg}^2$ overlap); 1,633,126 BGS and
  218,030–671,923 LRG lenses in the kSZ stack `[REL samples.csv]`.
- Beam-compensated $f_{\rm gas}(1')$ = 0.158 ± 0.031 (BGS), 0.155 ± 0.037 (LRG bin 1) `[F]`; S/N of the baryon
  depletion, measured against $f=1$: 31.56 and 24.46 `[LED]`.
- **The beam compensation is itself simulation-based.** The ACT beam smooths the kSZ profile, and the measured
  ratio is multiplied by $C_{\rm beam}$ to undo it: $C_{\rm beam}(1')$ = 2.42 (BGS) and 2.59 (LRG bin 1), the
  inverse mean beam factor of six simulations `[REL beam_factors.csv]`. This is a larger simulation input than
  $C$ itself. The calibration of §4 carries no beam, so it applies to the beam-compensated $f_{\rm gas}$, which
  exists for BGS and LRG bin 1 (your decision of 2026-12-08, D-24). LRG bins 2–4 have only the observed ratio
  and would need a calibration computed on beam-convolved maps (O-12, open).
- **Completeness weights:** f_gas v2.1 (neither probe carries the DESI completeness weights) is the default; v2.2
  (both) is not decided. The simulations have no fibre incompleteness.

### 6.2 Weighting galaxies by $M_*^{2/3}$

- **Why.** Low-mass galaxies sit in a wide range of haloes and trace matter and gas noisily; weighting towards
  massive galaxies gives a cleaner tracer (weighting explainer §2). It also down-weights the low-mass hosts in which
  mediation fails most (§4). The kSZ stacks can carry such weights already; here the same weights are applied to
  the SHAM galaxies and to the lensing.

![F6](img/fig6_weighting_sims.png)

**F6.** The simulated samples under the weighting: $C_{\mathcal F}(R)$ (top) and the window term
$W_{\mathcal F}(R)$ (bottom), unweighted (dashed), $M_*^{2/3}$ (solid) and with the floor (dotted), for the two SHAM
densities at $z\approx0.5$ and $z\approx0.26/0.30$. Convention C. `[F]`, `[DL]`. "With the floor" is the weight
$M_*^{2/3}+M_{\min}^{2/3}$, with $M_{\min}$ the mean stellar mass of the lowest tenth of the sample, as in the data.

- **Simulations** (F6): the galaxy–matter correlation coefficient $r^{\rm raw}_{gm}=P_{gm}/\sqrt{P_{gg}P_{mm}}$
  (shot noise kept in $P_{gg}$, so it cannot exceed 1), taken as its median over the response range of
  $\Delta\Sigma(1')$, rises under the weighting from 0.66–0.70 to 0.78–0.83. $C_{\mathcal F}(1')$ falls in all
  eight run–slice cells, from 1.059–1.257 to 1.044–1.141, entirely through $M_{\mathcal F}$ (the window term moves
  by at most 0.004). The spread across the FLAMINGO variants grows at $z\approx0.5$ (0.032 → 0.056) and shrinks at
  $z\approx0.26/0.30$ (0.045 → 0.021) `[DL]`. Reassigning the same weights to galaxies at random gives no gain,
  so the gain comes from the weight following the galaxy `[MW]`.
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
(bottom). Points: the data `[LW]`. Bands: the simulated samples, over the four runs and both SHAM densities, for
the two samples with a matching slice `[DL]`. `[F]`

- **Weighting does not raise $f_{\rm gas}$ in the data:** shift 0.987 ± 0.062 (BGS) and 0.951 ± 0.018 (LRG bins
  1–4 combined) `[LW]`; the simulations predict +3 to +9 per cent at $1'$ for LRG bin 1 and +3 to +16 for BGS
  `[F]`. The lensing gains as much as the kSZ, or more.
- **This is a test of $C$, not just a curiosity.** $x^{\rm T}_{\mathcal F}$ is a property of the fields and cannot
  depend on galaxy weights, so in the simulations $C$ falls exactly as much as the ratio rises. Applying the simulated
  $C$ to weighted and unweighted data gives $x$ about 10 per cent apart in LRG bin 1 (simulated shift 1.042 over
  $1'$–$6'$ `[F]` against 0.941 ± 0.032 measured, `[LW]` §4). It is the data's version of the two-sample test of §4
  (O-05): two weightings of one sample must give the same $x$.
- **Not physics yet.** Untested candidates `[LW]` §4:
  - the weighted BGS sits at higher redshift (+0.021), so the filter matching is off by ~8 per cent in radius;
  - scatter in the data's SED-fit (CIGALE) stellar masses, which can only pull the prediction towards 1, not below
    it (an argument made while writing this outline, unchecked);
  - the kSZ estimator's normalisation $\sigma_w/r_V$ ($\sigma_w$ is the weighted rms of the reconstructed
    velocities, $r_V$ their correlation with the true ones), which assumes the same velocity statistics for heavy
    and light galaxies;
  - SHAM against the DESI selection.

  The filter is not a candidate: both sides use the same one, and the simulated shift barely moved when the
  simulations were switched to it `[DL]`.

---

## 7. Results (to come)

- **The chain.** For each sample and aperture, from §2.7 and §5,
  $$
  x^{\rm T}_{\mathcal F}(R) = \underbrace{C^{\rm T}_{\mathcal F}\,\frac{Y_{gb}}{Y_{ge}}\,\frac{1}{w_e}}_{\text{simulations}}
  \times\underbrace{f_{\rm gas}(R)}_{\text{data}},\qquad
  S = B\,\frac{f_m^2}{(1-f_bx^{\rm T}_{\mathcal F})^2}
  $$
  at the aperture's effective $k$ ($\Delta\Sigma(1')$ responds at 2.1–9.1 $h\,{\rm Mpc}^{-1}$ at $z\approx0.5$
  `[DL]`), compared with the four runs' own $S(k)$ (F3). This is written with the baryon $C$
  and the galaxy-crossed step; the electron-$C$ form of §5 is the same product.
- **Inputs made (2026-12-08, `[DL]`):** $C^{\rm T}_{\mathcal F}$ and the $e\to b$ step with the data's filter at
  the four slices, with jackknife errors; their $M_*^{2/3}$-weighted versions at $z\approx0.5$ and
  $z\approx0.26/0.30$, without errors.
- **Inputs still to make:** a beamed calibration for LRG bins 2–4 (O-12); $w_e$ and the back-reaction away from
  $z\approx0.5$; errors on the weighted factors.
- **[RESULT: F8, $x^{\rm T}_{\mathcal F}(R)$ for five samples with the simulations]**
- **[RESULT: F9, $S(k_{\rm eff})$ against the simulations and the literature]**
- **Error budget (not computed):**

  | term | status |
  |---|---|
  | statistical (kSZ bootstrap + lensing jackknife) | in the release covariances `[REL]` |
  | $C$: cross-run spread | measured: 4.4–8.1 per cent over the four slices `[DL]` |
  | $C$: jackknife | measured, $\le0.009$ at $1'$ `[F]` |
  | $e\to b$ step | measured; large at $1'$ (§5) |
  | back-reaction | $z\approx0.5$ only (O-14) |
  | window residual $R\to k$ | +0.6 to +1.4 per cent at $z\approx0.5$ `[DL]` |
  | beam | open (O-12) |
  | velocity reconstruction $r_V$ | open (O-16) |

---

## 8. Systematics and limitations

- **Two code families, four runs.** A scatter estimated from four runs is itself uncertain by ~41 per cent
  (D-18), and three of the four are variants of one code. A third code family would address both (O-11, open).
- **Selection.** The simulated samples are the top $N$ by stellar mass; DESI's are colour-selected. There is no
  fibre incompleteness in the simulations.
- **The smallest aperture.** At $1'$ the filter responds out to $9\,h\,{\rm Mpc}^{-1}$ at $z\approx0.5$ and 14 at
  $z\approx0.26/0.30$ `[DL]`. The two codes disagree most there (§4), the back-reaction is quoted over 0.5–7
  only, and the runs' resolution at those wavenumbers has not been checked.
- **Redshift coverage of the simulation inputs.** The two codes' low-redshift snapshots differ (O-22), and the
  back-reaction is measured at $z\approx0.5$ only (O-14).
- **Observational.** The beam (O-12). The sky projection: a lens bin spans a range of redshift, so each aperture
  mixes wavenumbers and epochs, while the calibration uses one snapshot (O-13). The velocity reconstruction, a
  multiplicative factor on the kSZ only (O-16). The different footprints of the two probes (ACT ∩ DESI against
  ACT ∩ DESI ∩ HSC).
- **Convention T** for Route B is our reading. Uroš's statement of the route was written with the galaxy–matter
  amplitude $Y_{gm}$; taking that to be the lensing, total-matter amplitude $Y_{gt}$ is to be confirmed with him
  (O-19).

---

## 9. Open decisions and work, in order

**Decisions (yours, with Uroš where marked):**
1. Electrons or baryons as the headline (§5; D-05) **(Uroš)**.
2. Convention T for Route B (O-19) **(Uroš)**.
3. Completeness weights: f_gas v2.1 or v2.2.
4. Whether the weighting is in the main text or an appendix. The mass-weighted record `[MW]` §6 also leaves two
   points to you. (i) The "closure clause": a pre-registered numerical check, that a binned approximation of
   $C_{\mathcal F}$ reproduces the exact sum, passes its absolute threshold but is marginally worse for some
   weighted samples than for the unweighted one, which the predictions required it not to be. No quoted number
   uses the binned route; accept or not. (ii) How to define a host-mass weight for comparison.
5. Whether the Gate A verdict (D-18) stands as stated now that the two codes differ by 4.1 per cent at $1'$,
   $z\approx0.5$ (§4; `[DL]` §6).

**Work:**
1. Done 2026-12-08: $C$, the split and the $e\to b$ step with the data's filter, and the weighted samples (§4–§6,
   `[DL]`). What it left: a beamed calibration for LRG bins 2–4 (O-12), and a look at the $1'$ aperture's reach
   in $k$ (§8).
2. The error budget of §7.
3. The weighting tension: BGS redshift matching, the velocity normalisation, the $M_*$-scatter test.
4. The split and the weighted samples at $z\approx0.75$ and $1.0$, where only $C$ and the $e\to b$ step were run.
---

## Appendix A: where everything is

| key | file |
|---|---|
| `[F]` | `figures/2026-12/12-08/paper_outline/paper_outline_figures.txt` (git-ignored; rerun `scripts/cross_corr/plot_paper_outline.py` to regenerate) |
| `[SNR]` | `figures/2026-12/12-06/paper_outline/snr_by_weighting.txt`, from `scratch/snr_by_weighting.py` (both git-ignored) |
| `[DL]` | `docs/cross_corr/records/dsigma_lensing_record.md`; numbers in `data/cross_corr_C/dsigma_lensing/dsigma_lensing_analysis.{txt,npz}` |
| `[R2]` | `docs/cross_corr/records/tasks_7_to_10_record.md` |
| `[R3A]`, `[R3A-S4]` | `docs/cross_corr/records/round3a_record.md`; `data/cross_corr_C/round3a/stage4_backreaction.txt` |
| `[MW]` | `docs/cross_corr/records/mstar_weighted_record.md`; explainer `docs/mstar_weighting/README.md` |
| `[LW]` | DESIxHSC-Lensing `docs/lensing_mstarweight.md` |
| `[TS]` | ThumbStack_kSZ `docs/mstar_weighted_ksz.md` |
| `[REL]` | DESIxHSC-Lensing `zenodo_record_version2/` (`measurements_*.csv`, `samples.csv`, `beam_factors.csv`, `README.md`) |
| `[LED]` | DESIxHSC-Lensing `docs/paper_numbers_ledger.md` |
| O-*, D-* | `docs/cross_corr/open-items.md`, `docs/cross_corr/decisions.md` |
| derivations | `docs/cross_corr/mathematical_formalism.md`; narrative `programme_synthesis.md` |
| README | `docs/cross_corr/README.md`: status, rules and code map of the programme |
| simulation products | `data/cross_corr_C/dsigma_lensing/` (F1, F2, F4, F6 and the bands of F7), `data/cross_corr_C/round3a/stage4_backreaction.npz` (F3) |

---

## Appendix B: the programme's vocabulary

- **Routes.** Route B: $x$ from the kSZ over the lensing (this paper). Route A: from the kSZ, galaxy clustering and
  a theory matter spectrum (deferred).
- **Conventions.** Convention C: $m$ is the dark matter. Convention T: $m$ is replaced by the total matter $t$
  (used here). For baryons the two give calibration factors within 0.0077 of each other over $1'$–$6'$ at any
  slice `[DL]`.
- **Gates.** The programme's three checkpoints. A: the cross-run scatter of the calibration is small enough for a
  fixed calibration (passed, D-18, before the filter changed; see §4 and §9). B: the filter and the target field are
  frozen (reopened on the field, §5). C: the data are internally consistent (not reached).
- **Rounds.** Round two `[R2]` introduced $C$; Round 3A `[R3A]` added $C(k)$, the split
  $C_{\mathcal F}=W_{\mathcal F}M_{\mathcal F}$ and the back-reaction; the run of 2026-12-08 `[DL]` redid the
  filtered quantities with the data's filter.
- **D- and O- codes** are entries of `decisions.md` and `open-items.md`. Those cited above:

| code | in one line | status |
|---|---|---|
| D-05 | which field is the target, electrons or baryons | reopened; leans to baryons |
| D-10 | the earlier filter set, with $\Upsilon(R_0=1')$ as cross-check and the Park et al. transform dropped | superseded by D-24 |
| D-14 | the feedback dependence of $C$ is carried as a prior width | provisional |
| D-18 | Gate A passes, with the four-run caveat | settled |
| D-21 | the back-reaction is measured, not set to 1 | settled at $z\approx0.5$ |
| D-24 | the v2 filter (`DSigma_lensing`) is the programme's filter; no beam, no stamps in the calibration | settled |
| O-02 | a smooth difference-of-Gaussians kernel does not bring $C$ closer to 1 | done, before the filter changed |
| O-03 | a relation $C(x)$ across runs fails | done, before the filter changed |
| O-05 | $C(k)$ differs between the two host-mass halves of a sample | done |
| O-06 | the low-redshift gap between codes follows the snapshot, not the sample | done |
| O-11 | a third code family | open |
| O-12 | a calibration with the beam folded in | open |
| O-13 | sky projection and redshift evolution across a lens bin | open |
| O-14 | the back-reaction at $z\approx0.26$ | open |
| O-16 | the velocity-reconstruction factor on the kSZ | open |
| O-19 | confirming Convention T with Uroš | open |
| O-22 | the snapshot mismatch, FLAMINGO $z=0.30$ against TNG300-1 $z=0.26$ | open |
