# Weighting galaxies by stellar mass: kSZ data and simulations

*Written 2026-11-23 to explain the stellar-mass weighting work of 2026-11-19 to 2026-11-23, in the DESI kSZ data (ThumbStack_kSZ) and in the simulations (this repo). It is part of the same project as `docs/cross_corr/`, and uses its notation, but it is meant to be read on its own.*

This document explains; it is not the record. Every number in it is quoted from one of the sources below, with the source named, so the explanations can be checked against them:

- the data side: ThumbStack_kSZ `docs/mstar_weighted_ksz.md`;
- the simulation side: `docs/cross_corr/records/mstar_weighted_record.md` and `data/cross_corr_C/mstar_weighted/mstar_weighted_analysis.txt`;
- four one-off summaries in `figures/2026-11/11-23/` (git-ignored, computed from the committed outputs; see §11).

## Contents

1. [Summary](#1-summary)
2. [Why weighting can help: the optimal weight](#2-why-weighting-can-help-the-optimal-weight)
3. [The data: weighted kSZ stacks](#3-the-data-weighted-ksz-stacks)
4. [From a stack to a map: the weighted galaxy field](#4-from-a-stack-to-a-map-the-weighted-galaxy-field)
5. [Filtered amplitudes and the shot noise of a weighted field](#5-filtered-amplitudes-and-the-shot-noise-of-a-weighted-field)
6. [What r means, and which r can approach 1](#6-what-r-means-and-which-r-can-approach-1)
7. [The calibration factor C and why weighting moves it](#7-the-calibration-factor-c-and-why-weighting-moves-it)
8. [Results in the simulations](#8-results-in-the-simulations)
9. [What weighting does to f_gas](#9-what-weighting-does-to-f_gas)
10. [Caveats and open work](#10-caveats-and-open-work)
11. [Where everything is](#11-where-everything-is)
12. [Appendix A: a halo-model refresher](#appendix-a-a-halo-model-refresher)
13. [Appendix B: glossary](#appendix-b-glossary)
14. [References](#references)

---

## 1. Summary

**The question.** Your advisor asked two things.

1. Weight each galaxy of the kSZ stack by $M_*^{2/3}$, to see whether the signal-to-noise improves.
2. Do the same in the simulations, and show that the cross-correlation coefficients $r$ between galaxies and matter (and gas) move closer to 1.

The idea behind both: small galaxies sit in a wide range of halos, so they trace the matter and gas noisily ("stochasticity at the low-mass end"). Putting more weight on massive galaxies should give a cleaner tracer.

**What we found.**

1. **The data: the kSZ SNR rises.** Weighting by $M_*^{2/3}$ raises the kSZ SNR by 2–5 per cent in the four LRG bins and by 22 per cent in BGS (§3).
   - The stacked amplitude rises too, because the stack becomes a mass-weighted mean profile.
   - A floor in the weights (adding $M_{\min}^{2/3}$) lowers the noise, but gives up as much amplitude, so the SNR is unchanged.
2. **The simulations: r moves towards 1.** The simulations are TNG300-1 and three FLAMINGO feedback variants, each at two redshifts: eight run–redshift "cells". In every cell $M_*^{2/3}$ weighting raises the galaxy–matter coefficient $r_{gm}$ from about 0.70 to about 0.81, on the scales a $1'$ filter is sensitive to (§8).
   - The *stochasticity relative to the signal*, $1/r^2-1$, drops to 0.4–0.6 of its unweighted value.
   - Most of that (two-thirds to four-fifths, in logarithm) comes from the weighted galaxies being more strongly correlated with the matter (a larger bias). The rest comes from a smaller random scatter.
   - The galaxy–gas and galaxy–electron coefficients rise by the same amount.
   - A control with the same weight values shuffled among the galaxies gives *no* gain, so the effect comes from the weights following the mass.
3. **The calibration factor $C$ also moves towards 1.** $C$ is the factor that converts a gas-to-matter stack ratio into the baryon–matter cross-correlation of the programme. At a $1'$ aperture it falls from 1.11–1.25 to 1.05–1.13 (§7, §8).
   - All of the change is in the "mediation" part of $C$, which measures how much the gas around the galaxies is connected to them other than through the matter.
   - The "window" part, which comes from the filter, does not move.

**What it does not do, and what to watch.**

- **$C$ still depends on scale.** Under $M_*^{2/3}$, $C$ is 1.05–1.13 at $1'$ and 0.99–1.04 at $6'$, depending on run and redshift.
- **$C$ still depends on feedback.** The ordering of $C$ across the FLAMINGO feedback variants survives the weighting.
- **Weighting changes f_gas itself, not only its noise.** The weighted kSZ-to-lensing ratio is a mass-weighted mean, so it shifts up by 5–15 per cent at $1'$ and by 0–7 per cent at $6'$ (§9). The lensing must be weighted exactly as the kSZ is, and weighted results compared with weighted simulations.
- **The simulations predict a larger amplitude gain than the LRG data show.** The weighted/unweighted kSZ *amplitude* ratio is about 1.3 in the simulations against 1.07–1.14 in the LRG data; for BGS they agree (§9). The most likely reasons are the scatter in the measured stellar masses and the difference between the DESI LRG selection and the simulated samples. Both can be tested (§10).
- **Weighting by host-halo mass, done naively, fails.** Giving every galaxy its host's full mass hands most of the weight to a few hundred clusters, and $r$ gets *worse* (§8.3). A one-weight-per-host version is an open item.

---

## 2. Why weighting can help: the optimal weight

Start with the simplest case, which already contains the main idea.

Each galaxy $i$ gives one measurement $d_i$ of a common amplitude $s$ (for example, the stacked kSZ profile at one aperture), with its own expected response $a_i$ and noise $n_i$:
$$
d_i = a_i\,s + n_i,\qquad \langle n_i\rangle = 0,\qquad \langle n_i^2\rangle = \sigma_i^2 .
$$
A weighted estimator, normalised so that it is unbiased, is
$$
\hat s = \frac{\sum_i w_i d_i}{\sum_i w_i a_i},
\qquad
\mathrm{Var}(\hat s) = \frac{\sum_i w_i^2\sigma_i^2}{\left(\sum_i w_i a_i\right)^2}.
\tag{2.1}
$$

**The best weight.** Minimise the variance in (2.1) over the $w_i$. The Cauchy–Schwarz inequality, applied to the vectors $w_i\sigma_i$ and $a_i/\sigma_i$, gives
$$
\Big(\sum_i w_ia_i\Big)^2 = \Big(\sum_i (w_i\sigma_i)\frac{a_i}{\sigma_i}\Big)^2 \le \sum_i w_i^2\sigma_i^2\,\sum_i \frac{a_i^2}{\sigma_i^2},
$$
with equality when $w_i\sigma_i\propto a_i/\sigma_i$. So
$$
\boxed{\,w_i \propto \frac{a_i}{\sigma_i^2}\,}
\tag{2.2}
$$
Weight each object by its expected signal over its noise variance.

**For the kSZ stack** the noise is dominated by the CMB and the instrument, which are about the same for every galaxy, so $\sigma_i\approx\sigma$ and the best weight is simply proportional to the expected signal: $w_i\propto a_i$. This is the reasoning behind the minimum-variance kSZ estimator of Schaan et al. (2021), which weights by velocity and inverse noise variance. The kSZ signal of a galaxy is proportional to its optical depth, the number of free electrons in the aperture, which grows with halo mass. Halo mass grows with stellar mass (Appendix A). So $w = M_*^p$ is the natural family to try.

**What exponent?** A rough argument, not a derivation:

- **The naive answer is steep.** If the aperture caught each halo's whole gas, $a\propto M_{\rm gas}$. That rises at least linearly with halo mass: the gas mass–halo mass slope is $1.29^{+0.16}_{-0.10}$ in Akino et al. (2022). At the massive end, stellar mass rises only as about $M_h^{0.35\text{–}0.6}$ (Kravtsov, Vikhlinin & Meshscheryakov 2018). Together these would suggest $p\approx2$–4.
- **Two things push the useful $p$ down.** First, an aperture of $1'$–$6'$ catches only part of a massive halo's gas. Second, $M_*$ scatters at fixed halo mass, and the measured $M_*$ scatters around the true one: large weights on large measured $M_*$ then also amplify that noise.
- **What the data say.** The exponent $2/3$ was your advisor's choice. The data grid (§3.3) shows that for the LRGs the SNR changes by only 1–2 per cent between $p = 1/3$, $2/3$ and $1$. BGS prefers the steeper end: ×1.14, 1.22 and 1.23 for the three values.
- **A precedent.** Schaan et al. (2021) tried weighting the ACT kSZ stack by halo masses inferred from stellar masses (gas assumed linear in halo mass). They saw *no* SNR gain, and attributed it to scatter in the stellar-mass, stellar-to-halo and halo-to-gas conversions. A gentle weighting directly in $M_*$, as here, is less exposed to that scatter.

**How much can be gained.** Take $\sigma_i=\sigma$ and compare the SNR of a weighting $w$ with the unweighted one ($w=1$). From (2.1):
$$
\frac{\mathrm{SNR}_w}{\mathrm{SNR}_1}
= \frac{\langle wa\rangle}{\langle a\rangle\sqrt{\langle w^2\rangle}}
= \underbrace{\frac{\langle wa\rangle}{\langle w\rangle\langle a\rangle}}_{\text{amplitude gain}}
\times \underbrace{\frac{\langle w\rangle}{\sqrt{\langle w^2\rangle}}}_{\sqrt{N_{\rm eff}/N}} ,
\tag{2.3}
$$
where $\langle\cdot\rangle$ is a mean over the $N$ galaxies and
$$
N_{\rm eff} \equiv \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2} \le N .
\tag{2.4}
$$

- **The amplitude gain.** The first factor is the ratio of the weighted mean signal to the plain mean. It exceeds 1 when the weights favour the objects with larger signal.
- **The cost.** The second factor is always at most 1: unequal weights mean fewer objects effectively count. $N_{\rm eff}/N$ is the single number that measures how uneven the weights are.
- **Weights that carry no information.** Suppose the weights are uncorrelated with the signal, for example the right values shuffled among the wrong galaxies. Then the first factor is 1, and the SNR *drops* by $\sqrt{N_{\rm eff}/N}$.
- **The best case.** With the optimal $w=a$, (2.3) becomes $\sqrt{\langle a^2\rangle}/\langle a\rangle \ge 1$. The more spread the signals, the more weighting gains. This is why BGS, with its wide range of stellar masses, gains more than the LRGs.

**What the floor does.** With $w = M_*^p + M_{\min}^p$, the lightest galaxies all get about the same weight $\approx2M_{\min}^p$ instead of a vanishingly small one. That raises $N_{\rm eff}$ (less noise) but flattens the weighting (less amplitude gain). In the data the two effects cancel (§3.2). The floor has the same shape as the optimal halo weight found in simulations by Hamaus et al. (2010): linear in mass at high mass, approaching a constant at the low-mass end.

**Where "stochasticity" enters.** In (2.1) the response $a_i$ is a fixed number per galaxy. In reality two galaxies of the same stellar mass sit in different halos and carry different gas: $a_i$ scatters around what $M_*$ predicts. That scatter acts like extra noise on the objects whose $a_i$ is least predictable from $M_*$. In the field language of §6 it is part of the stochasticity $\sigma^2$, the part of the galaxy field that the matter does not predict.

---

## 3. The data: weighted kSZ stacks

*Source: ThumbStack_kSZ `docs/mstar_weighted_ksz.md` (2026-11-21). The v2 filter (`DSigma_lensing`) throughout; ACT-masked samples; CIGALE stellar masses.*

### 3.1 The estimator

The kSZ temperature of galaxy $i$, filtered at aperture $R$, is proportional to its optical depth $\tau_i(R)$ and to its line-of-sight velocity:
$$
T_i(R) = -\frac{T_{\rm CMB}}{c}\,\tau_i(R)\,v_{{\rm true},i} + n_i(R),
$$
where $n_i$ is CMB, instrument and foreground noise.

We do not know $v_{\rm true}$, only the velocity $v_i$ reconstructed from the galaxy density field. Its correlation coefficient with the true velocity, $r_V$, is $\approx0.65$ for LRG and 0.64 for BGS in our catalogues. The velocity-weighted stacking estimator and $r_V$ go back to Schaan et al. (2016, 2021); Qu et al. (2026) find $r\approx0.65$ for DESI DR2 LRGs.

The weighted estimator used in ThumbStack (`thumbstack.py`, the `ksz_mstarweight` and `ksz_mstar_*` estimators) is
$$
\hat T_w(R) = \frac{\sigma_w}{r_V}\,
\frac{\sum_i w_i v'_i\,T_i(R)}{\sum_i w_i v_i'^2},
\qquad
v'_i = v_i - \frac{\sum_j w_jv_j}{\sum_j w_j},
\qquad
\sigma_w^2 = \frac{\sum_i w_iv_i'^2}{\sum_i w_i}.
\tag{3.1}
$$

Reading it piece by piece:

- **A weighted regression.** $\sum w v' T/\sum w v'^2$ is the weighted least-squares slope of $T_i$ against $v'_i$. Since $\langle T_i\,|\,v_i\rangle \propto \tau_i\,\langle v_{\rm true}\,|\,v_i\rangle \propto \tau_i\,r_V\,v_i$, the slope is proportional to a weighted mean optical depth,
  $$\bar\tau_w(R) = \frac{\sum_i w_iv_i'^2\,\tau_i(R)}{\sum_i w_iv_i'^2}.$$
  The velocities are independent of the masses, so this is in effect the $w$-weighted mean of $\tau$. **A weighted stack therefore measures a mass-weighted mean profile, not the plain mean.** That is why the amplitude changes (§3.2).
- **The prefactor.** $\sigma_w/r_V$ converts the slope back to the temperature of a galaxy moving at the rms velocity, and undoes the dilution by the imperfect velocity reconstruction. It is the same for every aperture, so it cancels in every ratio and in the SNR.
- **The scale of $w$ cancels.** It appears in the numerator and the denominator, so units and factors of $h$ in the masses do not matter.
- **Why re-centre the velocities.** Suppose the stacked velocities have a small non-zero mean. Then any signal that does not depend on the velocity (a tSZ or dust residual, of the same sign for every galaxy) leaks into $\sum w v T$, in proportion to $\sum w v$. Subtracting the weighted mean makes $\sum w v' = 0$ exactly, so that leakage vanishes.
- **Errors.** 10,000 bootstrap resamples, the same for every estimator of a sample, so ratios between weightings have paired errors. SNR = $\sqrt{\chi^2}$ of the profile against zero, with the bootstrap covariance corrected for its finite number of resamples (the Hartlap factor).

**The link to the simulations.** $\tau_i(R)$ is the filtered electron column around galaxy $i$. So $\bar\tau_w(R)$, the quantity the weighted kSZ stack measures, is the $w$-weighted stack of the electron field. §4 shows that this equals a map-level cross-correlation of electrons with a weighted galaxy field, $Y_{g_we}$, which is what the simulations compute.

### 3.2 Results

| Sample | Unweighted SNR | $M_*^{2/3}$ | $M_*^{2/3}+M_{\min}^{2/3}$ |
|---|---|---|---|
| LRG z1 | 9.97 | 10.48 (×1.051) | 10.46 (×1.049) |
| LRG z2 | 10.86 | 11.45 (×1.054) | 11.37 (×1.046) |
| LRG z3 | 8.59 | 8.76 (×1.019) | 8.79 (×1.023) |
| LRG z4 | 5.36 | 5.57 (×1.039) | 5.54 (×1.034) |
| BGS | 8.10 | 9.88 (×1.220) | 9.75 (×1.204) |

*(ThumbStack `docs/mstar_weighted_ksz.md` §3.)*

![Weighted and unweighted kSZ stacks](img/data_ksz_stacks_weighted.png)

*The kSZ stacks with the v2 filter (`DSigma_lensing`), unweighted (black) and weighted by $M_*^{2/3}$ (orange), with bootstrap errors. BGS (right) shows the clear rise in amplitude.*

Equation (2.3) explains the pattern. The amplitude gain is the weighted/unweighted amplitude ratio, from a generalised-least-squares (GLS) fit of one amplitude to the two profiles over $1'$–$6'$ with the paired covariance.

| quantity | LRG | BGS |
|---|---|---|
| amplitude gain (weighted/unweighted) | 1.07–1.14 | $1.50\pm0.09$ |
| $N_{\rm eff}/N$ | 0.89–0.92 | 0.73 |
| $\sqrt{N_{\rm eff}/N}$, the cost factor | 0.94–0.96 | 0.85 |

The product is about 1.0–1.1 for LRG and 1.28 for BGS, close to the measured SNR gains of 1.02–1.05 and 1.22. (Not exact: the noise is not the same for every object, and the CMB noise is correlated between neighbouring galaxies.) BGS gains more because its stellar masses span a wider range, as §2 predicts.

**The floor.** Adding $M_{\min}^{2/3}$, with $M_{\min}$ the mean $M_*$ of the lightest 10 per cent of each sample:

- it halves the extra noise the weighting costs;
- but it gives up a similar share of the amplitude gain (1.04–1.09 for LRG, $1.38\pm0.07$ for BGS);
- so the SNR stays within 1 per cent of $M_*^{2/3}$ alone.

### 3.3 The grid of weightings

![SNR across weightings](img/data_ksz_snr_grid.png)

*SNR relative to unweighted, for $M_*^p$ with $p = 1/3$, $2/3$ and $1$, and three floor levels. For the LRGs, $M_*^{2/3}$ with or without a floor is as good as anything tried, and the exponent hardly matters. BGS gains more from steeper weights. The top weightings differ by 1–2 per cent, and no error on the SNR differences was computed, so the grid does not pick a winner.*

### 3.4 Side result: LRG z2 in the two galactic caps

![LRG z2 NGC and SGC](img/data_ksz_lrg_z2_caps.png)

The SGC stack of LRG z2 goes negative at large apertures (−2.41σ at $6'$) while NGC stays positive. Weighting does not remove this (−2.72σ). The tail therefore does not appear to come mainly from low-mass galaxies; that conclusion is provisional, because the weights change the mix only modestly ($N_{\rm eff}/N\approx0.9$).

### 3.5 The point that matters for f_gas

Since a weighted stack is a mass-weighted mean profile, a weighted kSZ stack can only be divided by a lensing $\Delta\Sigma$ **weighted the same way**. Otherwise numerator and denominator average over different mixtures of halos. §9 shows how much this matters.

---

## 4. From a stack to a map: the weighted galaxy field

The simulations do not stack velocities; they correlate maps. The bridge is that **a weighted stack is a map-level cross-correlation with a weighted galaxy field**, exactly.

**The maps.** Each simulation box is projected along one axis into 2D maps of the galaxy positions and of the continuous fields:

| label | field |
|---|---|
| $e$ | electrons (ionised gas), the kSZ analogue |
| $b$ | all baryons |
| $m$ | cold dark matter |
| $t$ | total matter, the lensing analogue |

Angles convert to comoving distances at the snapshot's redshift, which is why wavenumbers are quoted in $h/$Mpc although every spectrum here is a 2D spectrum of projected maps.

**The weighted galaxy field.** Put galaxy $i$ at position $\mathbf x_i$ with weight $w_i$, on a map of area $A$:
$$
n_w(\mathbf x) = \sum_i w_i\,\delta_{\rm D}(\mathbf x-\mathbf x_i),
\qquad
\bar n_w = \frac{\sum_i w_i}{A},
\qquad
\delta_{g_w} = \frac{n_w}{\bar n_w}-1 .
\tag{4.1}
$$

**The stack.** Let $F_R[\delta_X]$ be another field $X$ filtered at aperture $R$. The weighted stack is the weighted mean of the filtered field at the galaxy positions:
$$
\mathrm{St}_w(R) \equiv \frac{\sum_i w_i\,F_R[\delta_X](\mathbf x_i)}{\sum_i w_i}
= \frac{1}{A}\int d^2x\,\frac{n_w(\mathbf x)}{\bar n_w}\,F_R[\delta_X](\mathbf x)
= \big\langle(1+\delta_{g_w})\,F_R[\delta_X]\big\rangle_{\rm map} .
$$
The "1" term is the map mean of a filtered field, which is zero for a compensated filter such as $\Delta\Sigma$ (one whose weights sum to zero). So
$$
\boxed{\mathrm{St}_w(R) = \big\langle \delta_{g_w}\,F_R[\delta_X]\big\rangle_{\rm map} \equiv Y_{g_wX}(R)}
\tag{4.2}
$$
This is the **filtered amplitude** $Y_{\alpha\beta}$ of the cross_corr programme, with the weighted galaxy field in place of $g$.

**Consequences.**

- Every weighted quantity in the simulations is the unweighted machinery with $g\to g_w$: the galaxy map is deposited with weights $w_i$ instead of counts.
- The continuous fields are untouched, so amplitudes without $g$, such as $Y_{bm}$ and $Y_{mm}$, cannot change.
- The simulated kSZ observable is $Y_{g_we}$ and the simulated lensing observable is $Y_{g_wt}$.

---

## 5. Filtered amplitudes and the shot noise of a weighted field

### 5.1 A filtered amplitude is a filtered power spectrum

One equation makes most of what follows readable. Write the filter as a kernel $K_R(\boldsymbol\theta)$, with Fourier transform $\hat K_R(\mathbf k)$, so that $F_R[\delta] = K_R * \delta$. Then (4.2), written in Fourier space, is
$$
Y_{\alpha\beta}(R) = \int\frac{d^2k}{(2\pi)^2}\,\hat K_R(\mathbf k)\,P_{\alpha\beta}(k) .
\tag{5.1}
$$
**A filtered amplitude is the cross power spectrum, averaged over wavenumbers with the filter as weight.**

- A small aperture weights high $k$ (small scales); a large one weights low $k$.
- The $\Delta\Sigma$ kernel is positive inside $R$ and negative in a ring outside it, so $\hat K_R$ changes sign with $k$. That matters in §6.3.
- The **response range** $k_{05}$–$k_{95}$ quoted below is where the integrand of (5.1), evaluated with the CDM spectrum, has accumulated 5 and 95 per cent of its total. It is the range of $k$ a given aperture actually measures. For $\Delta\Sigma$ at $1'$ it is 1.8–7.4 $h/$Mpc at $z\approx0.5$ and 2.5–11.7 $h/$Mpc at $z\approx0.26/0.30$ (`mstar_weighted_analysis.txt`).

### 5.2 The shot noise

A field of points has a noise floor from its discreteness: for counts it is the familiar $1/\bar n$. With weights it changes.

Fourier transform (4.1) at $\mathbf k\ne0$, with the convention $P(k) = \langle|\tilde\delta(\mathbf k)|^2\rangle/A$:
$$
\tilde\delta_{g_w}(\mathbf k) = \frac{1}{\bar n_w}\sum_i w_i\,e^{-i\mathbf k\cdot\mathbf x_i},
\qquad
|\tilde\delta_{g_w}|^2 = \frac{1}{\bar n_w^2}\sum_{i,j}w_iw_j\,e^{-i\mathbf k\cdot(\mathbf x_i-\mathbf x_j)} .
$$
Split the double sum into $i=j$ ("self-pairs") and $i\ne j$.

- The **$i\ne j$ terms** carry the clustering.
- The **$i=j$ terms** do not depend on $\mathbf k$ at all: they sum to $\sum_iw_i^2/\bar n_w^2$. Divided by $A$, that is the Poisson (shot-noise) level,
$$
S_w = \frac{\sum_iw_i^2}{\bar n_w^2A} = A\,\frac{\sum_iw_i^2}{\left(\sum_iw_i\right)^2} = \frac{A}{N_{\rm eff}} .
\tag{5.2}
$$

**Interpretation.**

- A weighted sample is as noisy as an unweighted one with $N_{\rm eff}$ objects: the same $N_{\rm eff}$ as (2.4).
- For unit weights $N_{\rm eff}=N$, and (5.2) is the usual $1/\bar n$.
- In a filtered auto-amplitude, putting the constant $S_w$ into (5.1) gives $S_w\int\hat K_R\,d^2k/(2\pi)^2 = S_w\,K_R(0)$, the kernel's value at zero separation times the Poisson level. The code subtracts this self-pair term using $N_{\rm eff}$ for weighted samples. Using the count $N$ instead would have been wrong by the factor $N/N_{\rm eff}$: 1.07 for the floor weighting at best, and up to 4.7 for host-mass weighting.

---

## 6. What r means, and which r can approach 1

### 6.1 The Fourier coefficient and stochasticity

For two fields, the cross-correlation coefficient at wavenumber $k$ is
$$
r_{gm}(k) = \frac{P_{gm}(k)}{\sqrt{P_{gg}(k)\,P_{mm}(k)}} .
\tag{6.1}
$$
It is a correlation coefficient mode by mode, so $|r|\le1$. It equals 1 only if $\delta_g$ is, at that $k$, an exact multiple of $\delta_m$.

To see what pulls it below 1, split the galaxy field into the part that follows the matter and the rest:
$$
\delta_g(\mathbf k) = \beta(k)\,\delta_m(\mathbf k) + \epsilon(\mathbf k),
\qquad
\beta \equiv \frac{P_{gm}}{P_{mm}},
\qquad
\langle\epsilon\,\delta_m\rangle = 0 .
\tag{6.2}
$$
Here $\beta$ is the (scale-dependent) galaxy–matter bias. $\epsilon$ is everything in the galaxy field the matter does not predict; its power $\sigma^2(k)\equiv P_{\epsilon\epsilon}$ is the **stochasticity**. Then $P_{gg} = \beta^2P_{mm}+\sigma^2$, and substituting into (6.1),
$$
\boxed{\frac{1}{r_{gm}^2}-1 = \frac{\sigma^2(k)}{\beta^2(k)\,P_{mm}(k)}}
\tag{6.3}
$$
the **stochasticity relative to the signal**, plotted in the lower row of the first simulation figure (§8.1).

So $r\to1$ means the noise in the galaxy field becomes small compared with the part of the galaxy field that follows the matter. Since $P_{mm}$ does not change with the weighting, (6.3) gives the effect of a weighting as a ratio:
$$
\frac{(1/r^2-1)_w}{(1/r^2-1)} = \frac{\sigma^2_w/\sigma^2}{(\beta_w/\beta)^2} ,
\qquad
\ln\frac{(1/r^2-1)_w}{(1/r^2-1)} = \ln\frac{\sigma^2_w}{\sigma^2} - 2\ln\frac{\beta_w}{\beta} .
\tag{6.4}
$$
Weighting can lower it in two ways, and the logarithm splits the change between them:

- **Larger signal:** raise $\beta$, by weighting towards objects more strongly correlated with the matter.
- **Smaller noise:** lower $\sigma^2$, by weighting so that the galaxy field follows the mass more closely.

§8.1 measures both.

### 6.2 With or without the shot noise

$\sigma^2$ includes the shot noise of §5. Two versions of $r$ are in use:

- $r^{\rm raw}$ keeps it, exactly as (6.1) with the measured $P_{gg}$.
- $r^{\rm sub}$ subtracts the Poisson level, using $P_{gg}-S_w$, i.e. $\sigma^2\to\sigma^2-S_w$.

The cross_corr records so far used the subtracted convention, because that is the clustering of the galaxies themselves. But for the halos here it is **not bounded by 1**. For the unweighted samples, $\sigma^2/S_w\approx0.56$–$0.68$ at $k=2$–$7\,h/$Mpc (`mstar_weighted_analysis.txt`): the galaxy field is *less* noisy than Poisson. Then $\sigma^2-S_w<0$, and $r^{\rm sub}>1$; it reaches 2.3–2.9 at $7\,h/$Mpc.

**Why the field is sub-Poisson: halo exclusion.** Two halos cannot overlap, so at separations smaller than about the sum of their radii there are *fewer* pairs than in a random distribution. That deficit is a negative correlation at small separations, and it lowers $P_{gg}$ below the Poisson level. Massive halos exclude each other over larger distances, so this matters most for samples like ours, which are mostly central galaxies of $\sim10^{13}\,M_\odot/h$ halos.

- Baldauf et al. (2013) show that exclusion gives a negative, sub-Poisson correction to the stochasticity.
- Ginzburg, Desjacques & Chan (2017) show that the halo shot noise becomes increasingly sub-Poisson at high mass.

**Why the noise can fall while the shot noise rises.** Weighting raises the Poisson level $S_w = A/N_{\rm eff}$ by $N/N_{\rm eff}\approx1.2$–1.3 for $M_*^{2/3}$. But it also makes the field *more* sub-Poisson: $\sigma^2/S_w$ falls from 0.56–0.68 to 0.33–0.51. Since $\sigma^2 = S_w\times(\sigma^2/S_w)$, the net change in $\sigma^2$ is a fall, of 7–27 per cent (§8.1).

**Consequence for $r$.** Because the field gets more sub-Poisson, $r^{\rm sub}$ moves *further* above 1 while $r^{\rm raw}$ moves towards 1. Only $r^{\rm raw}$ can show "moves towards 1". It is also the honest statistic for a tracer: it measures how well the actual weighted galaxy field, noise and all, follows the matter. That is why it is the headline (`docs/cross_corr/decisions.md` D-23).

**The idea in the literature.** Weighting halos by mass to suppress the noise relative to the matter field is an established idea, studied in N-body simulations with the *true* halo mass:

- **Seljak, Hamaus & Desjacques (2009)** weighted central galaxies by their halo mass. At a number density of $3\times10^{-4}\,(h/{\rm Mpc})^3$ they cut the noise relative to the matter power by up to a factor of 10 compared with uniform weighting. Their argument: mass and momentum conservation stop the dark matter from developing a white-noise term on large scales, so a field weighted like the mass follows it more closely.
- **Hamaus et al. (2010)** derived the optimal weight. It matches linear mass weighting at high masses and approaches a constant at the low-mass end. They also found that the noise is not Poisson.
- **Cai, Bernstein & Sheth (2011)** showed that the optimal weight beats plain mass weighting.
- **Liu, Yu & Li (2021)** found that mass information raises the tracer–matter cross-correlation.

What is new here, as far as a literature search on 2026-11-23 found, is twofold. We weight by *stellar* mass, the quantity available in the data, rather than by true halo mass. And we follow the weighting through to the calibration factor $C$. The search found no paper that weights by stellar mass or luminosity to reduce stochasticity, none that weights lenses in galaxy–galaxy lensing, and none that discusses $C$.

### 6.3 The filtered r is not a correlation coefficient

The programme's r-profiles use filtered amplitudes, $r^F_{\alpha\beta}(R) = Y_{\alpha\beta}/\sqrt{Y_{\alpha\alpha}Y_{\beta\beta}}$. By (5.1), each $Y$ is a $\hat K_R$-weighted average of a spectrum, so $r^F$ is a ratio of averages, not an average of the Fourier $r(k)$. Nothing bounds it by 1. Three effects push it away from 1 even for perfectly correlated fields:

- the two fields' spectra have different shapes across the filter's range;
- the $\Delta\Sigma$ kernel's $\hat K_R$ changes sign, so the averages can partly cancel;
- the galaxy self-pairs sit in the denominator.

That is why this document leads with the Fourier $r^{\rm raw}(k)$ and lists $r^F$ only for continuity.

---

## 7. The calibration factor C and why weighting moves it

### 7.1 What C is for

The programme wants the baryon–matter ratio $x = P_{bm}/P_{mm}$, which sets the baryonic suppression of the matter power spectrum. A gas stack around galaxies measures $Y_{gb}$, and a lensing stack measures $Y_{gm}$. Their ratio is not $x$, because the galaxies sit in between. The exact relation is
$$
x_F \equiv \frac{Y_{bm}}{Y_{mm}} = C\,\frac{Y_{gb}}{Y_{gm}},
\qquad
C = \frac{Y_{bm}\,Y_{gm}}{Y_{mm}\,Y_{gb}} = \frac{r_{bm}\,r_{gm}}{r_{gb}} .
\tag{7.1}
$$
$C$ has to come from the simulations, and the whole simulation effort exists to show that it is close to 1 and stable across codes and feedback models.

**Which fields.** Following the record, $C$ here is built from all baryons ($b$) and cold dark matter ($m$). The data measure electrons ($e$) and lensing measures total matter ($t$); those differences are separate steps of the programme:

- the electron-to-baryon step (`docs/cross_corr/decisions.md` D-05);
- the $m\to t$ step ("Convention T", D-08). Replacing $m$ by $t$ in (7.1) changes $C$ at $1'$ by at most 0.6 per cent here, weighted or not (`figures/2026-11/11-23/mstar_weighted_convention_T_check.txt`).

### 7.2 When C is exactly 1: mediation

Suppose the gas is the matter, transformed in some scale-dependent way, plus noise that the galaxies do not know about:
$$
\delta_b(\mathbf k) = \eta(k)\,\delta_m(\mathbf k) + \epsilon_b(\mathbf k),
\qquad
\langle\epsilon_b\,\delta_m\rangle = \langle\epsilon_b\,\delta_g\rangle = 0 .
\tag{7.2}
$$
Then $P_{bm}=\eta P_{mm}$ and $P_{gb}=\eta P_{gm}$. The Fourier-space version of $C$,
$$
C(k)=\frac{P_{bm}P_{gm}}{P_{mm}P_{gb}} = 1 ,
$$
for *any* $\eta(k)$, however strong the feedback. This is **mediation**: the galaxies "see" the gas only through the matter.

The first condition in (7.2) is just a definition of $\eta = P_{bm}/P_{mm}$, the gas transfer function. The physics is all in the second condition, that the leftover gas field is uncorrelated with the galaxies. $C(k)-1$ measures how much the gas around the galaxies is connected to them other than through the matter.

### 7.3 Two reasons C_F differs from 1

The filtered $C_F$, built from the $Y$'s, differs from 1 even if $C(k)=1$ at every $k$. To see why, put (5.1) into (7.1), using $P_{bm}=\eta P_{mm}$ and $P_{gm}=\beta P_{mm}$, and write $\langle f\rangle$ for the $\hat K_RP_{mm}$-weighted average of a function $f(k)$:
$$
\langle f\rangle \equiv \frac{\int d^2k\,\hat K_R\,f\,P_{mm}}{\int d^2k\,\hat K_R\,P_{mm}} .
$$
Then $Y_{bm}\propto\langle\eta\rangle$, $Y_{gm}\propto\langle\beta\rangle$ and $Y_{mm}\propto1$.

The remaining amplitude, $Y_{gb}$, is what mediation is about. Define the **mediated** galaxy–gas amplitude, what $Y_{gb}$ would be if (7.2) held exactly:
$$
Y^{\rm med}_{gb} \equiv \int\frac{d^2k}{(2\pi)^2}\,\hat K_R\,\eta\,P_{gm} \;\propto\; \langle\eta\beta\rangle .
$$
Round 3A (`docs/cross_corr/records/round3a_record.md`) split $C_F$ exactly into two factors, $C_F = W_F\,M_F$:
$$
M_F \equiv \frac{Y^{\rm med}_{gb}}{Y_{gb}},
\qquad
W_F \equiv \frac{C_F}{M_F} = \frac{Y_{bm}\,Y_{gm}}{Y_{mm}\,Y^{\rm med}_{gb}} = \frac{\langle\eta\rangle\langle\beta\rangle}{\langle\eta\beta\rangle} .
\tag{7.3}
$$

- **$M_F$, the mediation term.** It is 1 whenever mediation holds at every $k$, because then $Y_{gb}=Y^{\rm med}_{gb}$. It measures genuine mediation failure.
- **$W_F$, the window term.** It is present even under perfect mediation. It is 1 if $\eta$ or $\beta$ is constant across the filter's range. It depends only on the *shapes* of the gas transfer $\eta(k)$ and the galaxy bias $\beta(k)$, not on how the galaxies connect to the gas.

Round 3A found that the mediation failure comes from **galaxies in lower-mass hosts**. It split the unweighted sample at its median host mass. For the low-mass half, $C(k)$ reached 1.2–1.36 at $k=2$–$7\,h/$Mpc. The high half was within 1–2 per cent of 1 up to $k=5\,h/$Mpc in TNG300-1 and FLAMINGO fiducial (and 6–10 per cent off in the strong-feedback runs). The natural reading: gas depletion depends on halo mass, and the galaxies select halos. So the leftover gas field $\epsilon_b$ correlates with the galaxies through their host masses.

### 7.4 Why weighting moves M but not W

- **$M_F$ falls.** Weighting by $M_*^{2/3}$ shifts the effective sample towards massive hosts, where mediation nearly holds.
- **$W_F$ stays.** It depends on $\eta(k)$, which has nothing to do with the galaxies, and on the *shape* of $\beta(k)$. Weighting rescales $\beta$ (§8.1) but barely reshapes it, and a rescaling cancels in (7.3).

Both are what the simulations show (§8.4): $W_F$ at $1'$ moves by at most 0.004.

---

## 8. Results in the simulations

**Runs.** TNG300-1, and FLAMINGO L1_m9 fiducial, Jet_fgas−4σ and fgas−8σ, each at two redshifts:

- $z\approx0.5$: snapshot 67 in both suites;
- $z\approx0.26/0.30$: TNG300-1 snapshot 80 ($z=0.26$) and FLAMINGO snapshot 71 ($z=0.30$, the nearest FLAMINGO output to the BGS mean redshift).

These 4 runs × 2 redshifts are the **eight cells** that every range below spans.

**Galaxy samples.** Galaxies are chosen by subhalo abundance matching (SHAM): rank the subhalos by stellar mass and keep the top $N$ that match a target number density (Appendix A). There are two densities: $5\times10^{-4}$ (LRG-like) and $10^{-3}$ (BGS-like) $(h^{-1}{\rm cMpc})^{-3}$.

- **The "fiducial samples"** are the realistic pairings: LRG-like at $z\approx0.5$ and BGS-like at $z\approx0.26/0.30$. Tables quote these.
- **The other two combinations** (BGS-like at $z\approx0.5$, LRG-like at $z\approx0.26/0.30$) were run as a check of the density dependence. They behave the same way, and are the second and fourth columns of the figures.

**Weightings of the same objects.**

- unweighted;
- $M_*^{2/3}$ (code label `ms23`);
- $M_*^{2/3}+M_{\min}^{2/3}$, lowest 10 per cent as in the data (`ms23f10`);
- host mass, each galaxy given its parent FoF halo's mass (`mh`).

The stellar mass is `SubhaloMStar`, the total bound stellar mass.

**Filter.** All filtered quantities use the $\Delta\Sigma$ filter (`DSigma`, the v1 filter), on the frozen grid of apertures from $1'$ to $6'$ (extended to $10'$ as a diagnostic). The Fourier quantities ($r(k)$, $C(k)$) do not depend on a filter.

(Job 61760874; `docs/cross_corr/records/mstar_weighted_record.md`.)

### 8.1 r moves towards 1

![r_gm and stochasticity](img/sim_r_gm_stochasticity.png)

*Top: $r^{\rm raw}_{gm}(k)$ for every run (colour); unweighted (dashed), $M_*^{2/3}$ (solid) and with the floor (dotted). Bottom: the stochasticity relative to the signal, (6.3), divided by its unweighted value. Grey band: the response range of $\Delta\Sigma$ at $1'$ (§5.1). Columns: the four sample–redshift combinations; the first and third are the fiducial samples.*

The median $r^{\rm raw}_{gm}$ over the grey band, fiducial samples (record §3):

| | unweighted | $M_*^{2/3}$ | with floor | host mass |
|---|---|---|---|---|
| range over the eight cells | 0.67–0.71 | 0.79–0.84 | 0.77–0.82 | 0.55–0.60 |

**Is it more signal or less noise?** Apply (6.4) at $k=2$ and $5\,h/$Mpc. The ranges below pool both wavenumbers and the eight cells (`figures/2026-11/11-23/mstar_weighted_beta_sigma_decomposition.txt`):

| weighting | $\beta_w/\beta$ | $\sigma^2_w/\sigma^2$ | change in $1/r^2-1$ |
|---|---|---|---|
| $M_*^{2/3}$ | 1.25–1.38 | 0.73–0.93 | ×0.39–0.60 |
| with floor | 1.15–1.23 | 0.77–0.89 | ×0.53–0.67 |
| host mass | 1.6–2.8 | 5.2–11.5 | ×1.28–2.12 |

Under $M_*^{2/3}$ both effects help, and the larger bias does more: $\beta^2$ rises by a factor 1.56–1.90, while $\sigma^2$ falls by 7–27 per cent. In the logarithm of (6.4) the bias term carries two-thirds to four-fifths of the change.

- **Why the bias rises.** At these wavenumbers ($k\sim2$–$7\,h/$Mpc, inside halos) the galaxy–matter cross power is dominated by the matter of the galaxies' own halos (the "one-halo term", Appendix A). It grows steeply with host mass, and the weights favour massive hosts.
- **The other legs follow.** $r^{\rm raw}_{gb}$ and $r^{\rm raw}_{ge}$ rise by about 0.1 together with $r_{gm}$ (record §3).

### 8.2 The control: the gain needs the weight to follow the galaxy

![Control and weight budget](img/sim_control_weight_budget.png)

*TNG300-1, $z\approx0.5$, LRG-like sample. Left: $r^{\rm raw}_{gm}(k)$ for the unweighted (black dashed), $M_*^{2/3}$ (blue solid), floor (blue dotted) and host-mass (red dash-dot) samples, and for the $M_*^{2/3}$ weight values shuffled among the same galaxies (grey, five draws). Right: the fraction of the total weight in hosts above a given host mass, for each weighting.*

With shuffled weights $r^{\rm raw}_{gm}$ lies between 0.60 and 0.68 over $k = 1$–$7\,h/$Mpc, *below* unweighted. That is what §2 and §5 predict for weights that carry no information about mass: $\beta$ cannot rise, while the Poisson level rises by $N/N_{\rm eff}$. So the gain is physical, not an artefact of the weighting machinery.

The right panel shows how gently $M_*^{2/3}$ shifts weight towards massive hosts, compared with host-mass weighting.

### 8.3 Why host-mass weighting failed

Giving every galaxy its host's full FoF mass sounded like an ideal tracer, but it double-counts. A host with $N_h$ sample galaxies carries total weight $N_hM_h$. Satellites become more numerous in more massive hosts, so the per-host weight grows *faster* than linearly with mass.

The relevant noise count is the number of independent *hosts*,
$$
N_{\rm eff,host}=\frac{\big(\sum_hW_h\big)^2}{\sum_hW_h^2},
\qquad
W_h=\sum_{i\in h}w_i .
$$
In TNG300-1 at $z\approx0.5$ (LRG-like sample; `figures/2026-11/11-23/mstar_weighted_host_sharing_TNG300-1_67.txt`):

| weighting | $N_{\rm eff,host}$ | share of the weight in hosts above $10^{14}\,M_\odot/h$ |
|---|---|---|
| unweighted | 2,836 (of 3,601 distinct hosts) | 8 per cent |
| $M_*^{2/3}$ | 2,234 | 12 per cent |
| host mass | 289 | 41 per cent |

The host-mass map is effectively a few hundred clusters. Its noise is super-Poisson ($\sigma^2/S_w$ up to 1.8 at $k=2\,h/$Mpc and more at lower $k$), because galaxies sharing a host are not independent. So $r$ falls.

This is a property of that particular definition, not of halo-mass weighting in general. Seljak, Hamaus & Desjacques (2009) weighted *central* galaxies, one per host, by halo mass. Weighting each host once is open item B (§10).

### 8.4 C moves towards 1, through M only

![C(k), C_F, W_F](img/sim_calibration_C.png)

*Top: the Fourier-space $C(k)$. Middle: the filtered $C_F(R)$ for $\Delta\Sigma$. Bottom: the window term $W_F(R)$. Line styles as before. Grey in rows 2–3: beyond the $1'$–$6'$ range of the data.*

Fiducial samples, $\Delta\Sigma$ at $1'$, ranges over the eight cells (record §3):

| | unweighted | $M_*^{2/3}$ | with floor | host mass |
|---|---|---|---|---|
| $C_F$ | 1.105–1.249 | 1.046–1.129 | 1.066–1.164 | 0.956–1.036 |
| $M_F$ | 1.041–1.160 | 0.996–1.066 | 1.015–1.082 | 0.932–0.994 |
| $W_F$ | 1.028–1.077 | 1.028–1.076 | 1.028–1.076 | 1.012–1.048 |
| median $\lvert C(k)-1\rvert$ over the response range | 0.049–0.120 | 0.007–0.055 | 0.012–0.072 | 0.023–0.072 |

Three readings:

- **The weighting works where §7.4 said it would.** $M_F$ falls towards 1; $W_F$ stays put.
- **Host-mass weighting overshoots** to $C<1$. That suggests the most massive hosts have $C(k)$ below 1, but they were not measured separately.
- **The scale and feedback dependence survive.** Under $M_*^{2/3}$, $C_F$ is 1.05–1.13 at $1'$ and 0.99–1.04 at $6'$. At $z\approx0.5$, $C_F(1')$ is 1.046, 1.086 and 1.124 for FLAMINGO fiducial, Jet and fgas−8σ (1.105, 1.138 and 1.166 unweighted), so the spread even grows slightly, from 0.061 to 0.078. Weighting gives a smaller $C$, not a feedback-independent one, so the feedback prior on $C$ (`docs/cross_corr/decisions.md` D-14) stays.

---

## 9. What weighting does to f_gas

![kSZ and lensing gains, f_gas shift](img/sim_observables_fgas_shift.png)

*Top: the simulated kSZ-like amplitude gain $Y^w_{ge}/Y_{ge}$ against $R$. Purple bands: the data's weighted/unweighted amplitude for the matching samples (filled: $M_*^{2/3}$; hatched: with the floor). Middle: the lensing-like gain $Y^w_{gt}/Y_{gt}$. Bottom: the shift of the f_gas-like ratio $Y_{ge}/Y_{gt}$. Solid lines $M_*^{2/3}$, dotted with the floor. The simulations use the v1 filter (`DSigma`); the data use the v2 filter (`DSigma_lensing`).*

### 9.1 The weighted ratio is a mass-weighted f_gas

At small apertures both stacks are dominated by each galaxy's own halo. Write $M_{e,i}(R)$ and $M_{t,i}(R)$ for the electron and total mass of galaxy $i$'s halo inside the aperture. Then, up to constants that cancel,
$$
\frac{Y^w_{ge}}{Y^w_{gt}} \approx \frac{\sum_iw_iM_{e,i}}{\sum_iw_iM_{t,i}}
= \frac{\sum_i\big(w_iM_{t,i}\big)\,f_i}{\sum_i w_iM_{t,i}},
\qquad f_i\equiv\frac{M_{e,i}}{M_{t,i}} .
\tag{9.1}
$$
**The ratio is a mean of the per-halo gas fraction $f_i$, weighted by $w_iM_{t,i}$.**

- Unweighted ($w=1$), the weight is already the halo's mass in the aperture.
- Mass weighting tilts it further towards massive halos.
- Massive halos have *higher* gas fractions, because feedback expels less of their gas. Observed examples: the total baryon fraction rises by about 25 per cent from $M_{500}\approx5\times10^{13}$ to $7\times10^{14}\,M_\odot$ (Giodini et al. 2009). The gas mass–halo mass slope is $1.29^{+0.16}_{-0.10}$, steeper than self-similar (Akino et al. 2022). See also Gonzalez et al. (2013).
- So the weighted ratio is larger.
- At large apertures both stacks trace the same large-scale structure, and the ratio approaches a ratio of large-scale biases, which weighting changes much less.

That is the pattern in the bottom row. The ranges below are over the four runs and both samples at each redshift (`figures/2026-11/11-23/mstar_weighted_gains_fgas_shift.txt`):

| redshift, weighting | shift at $1'$ | shift at $6'$ |
|---|---|---|
| $z\approx0.5$, $M_*^{2/3}$ | +5 to +9 per cent | 0 to +3 per cent |
| $z\approx0.26/0.30$, $M_*^{2/3}$ | +5 to +15 per cent | +2 to +7 per cent |
| either, with the floor | about two-thirds of the above | |

At lower redshift the same physical scale spans more arcminutes, so the halo-dominated regime reaches larger $R$.

**What this means for the paper's f_gas.** Weighting does not just make the same f_gas less noisy: it measures a *different*, mass-weighted f_gas, with a slightly different radial shape. That is fine, and arguably more interpretable, provided:

- the lensing is weighted identically (§3.5);
- weighted data are compared with weighted simulations, as in the bottom row.

### 9.2 Simulations against data: the amplitude gain

| | simulations, $M_*^{2/3}$ (mean of the ratio over $1'$–$6'$) | data, $M_*^{2/3}$ (GLS fit, §3.2) |
|---|---|---|
| LRG-like, $z\approx0.5$ | 1.29–1.37 | 1.07–1.14 (LRG bins) |
| BGS-like, $z\approx0.26/0.30$ | 1.45–1.48 | $1.50\pm0.09$ |

BGS agrees; the LRGs do not. Candidate reasons, roughly in order of how likely they seem:

1. **Scatter in the measured stellar masses.** CIGALE masses scatter around the true ones. Scatter in the weights weakens their link to the true mass and with it the amplitude gain (the first factor of (2.3) falls). The simulations use exact masses, so their gain is an upper bound. Schaan et al. (2021) blamed exactly this kind of scatter for seeing no gain from mass weighting. This is testable here (§10).
2. **The samples differ.** The DESI LRGs are colour-selected, not the top-$N$ by stellar mass. Their weights are also less spread than the simulated ones ($N_{\rm eff}/N$ 0.89–0.92 in the data, 0.82–0.84 in the simulations), and less spread means less gain.
3. **Different filters and summaries.** The data use the v2 filter (`DSigma_lensing`) and a GLS amplitude; the simulation numbers are a plain mean of $\Delta\Sigma$ ratios.

---

## 10. Caveats and open work

**Could be resolved in this repo:**

| item | what it would show | rough cost |
|---|---|---|
| **A. Scatter in $M_*$.** Add log-normal scatter to the weighting mass at a few levels (selection unchanged). | Whether it brings the simulated LRG gain down to the data's 1.07–1.14, and how much of the $r$ and $C$ improvement survives with realistic masses. Needs the scatter levels from the CIGALE fits. | one config entry per level; one 40-min interactive run |
| **B. Host mass, once per host.** $w_i = M_{\rm host}/N_{{\rm gal},h}$. | The ideal-tracer reference that the naive version was meant to be (§8.3). | same run as A |
| **C. Error bars.** A paired 16-block jackknife on $r^F$ and $C_F$, by adding the weights option to `make_calibration_factor.py`. | Whether the shifts are significant. They look large next to the earlier jackknife errors on $C$, but are not yet measured. | code plus one run |
| **D. The paper's filter.** $C_F$ with the v2 filter (`DSigma_lensing`). | The calibration with the filter the data use. The Fourier $r(k)$ does not depend on the filter. | the kernel must be added to the exact sums |

**Open decisions** (record §6):

- **The definition of host-mass weighting** (B).
- **One acceptance check failed marginally.** Before the run, the predictions file required that, for every weighted sample, $C_F$ computed in two independent ways (from binned spectra and from exact sums) agree to 0.5 per cent, *and* no worse than for the unweighted sample. All agree to better than 0.15 per cent. But in 12 of the 48 weighted sample–cell combinations (6 weighted samples × 8 cells) the agreement is very slightly worse than the unweighted sample's. No quoted number uses the binned route. Whether to accept is your call.

**Cannot be resolved here:**

- **The lensing must be weighted the same way.** This is in DESIxHSC-Lensing, and needed for any weighted f_gas (§3.5, §9.1).
- **SHAM samples are not the DESI selections.**
- **Four runs, two code families.** A scatter estimated from four runs has a relative uncertainty of about 40 per cent (`docs/cross_corr/decisions.md` D-18).
- **The remaining scale and feedback dependence of $C$.** That is physics to report, not to fix.
- **Presentation.** A paper has to define $r$ with the shot noise included and say why. The Poisson-subtracted version moves the other way (§6.2).

**Predictions.** They were written before the run (`docs/cross_corr/predictions/2026-11-21_mstar_weighted.md`) and scored in the record §4. Two misses are worth knowing:

- the rise of $r^{\rm raw}_{gm}$ under $M_*^{2/3}$ was predicted to be at most 0.03, and was up to 0.15;
- host-mass weighting was predicted to be the best tracer and was the worst.

---

## 11. Where everything is

| what | where |
|---|---|
| Data: weighted kSZ stacks, SNR, checks | ThumbStack_kSZ `docs/mstar_weighted_ksz.md`; estimator in `thumbstack.py` (`ksz_mstarweight`, `ksz_mstar_*`) |
| Simulations: record, numbers, scored predictions | `docs/cross_corr/records/mstar_weighted_record.md`; `docs/cross_corr/predictions/2026-11-21_mstar_weighted.md`; decision D-23 in `docs/cross_corr/decisions.md` |
| Code | `scripts/cross_corr/make_ck_spectra.py` (option `round3a.weightings`); `scripts/cross_corr/round3a_lib.py` (`galaxy_weights`, `effective_number`); `scripts/cross_corr/mstar_weighted_analysis.py` |
| Configs, runner, tests | `scripts/configs/cross_corr/mstar_weighted_{z05,z026}.yaml`; `scripts/cross_corr/runINT_mstar_weighted.sh`; `tests/test_mstar_weighted.py` |
| Outputs | `data/cross_corr_C/mstar_weighted/` (spectra and `mstar_weighted_analysis.txt`) |
| Figures in this document | `docs/mstar_weighting/img/`. They are copies: simulation figures from `figures/2026-11/11-22/`, data figures from ThumbStack `desi/figures/2026-11/11-19/` and `11-20/`. Both originals are git-ignored. |
| One-off summaries | `figures/2026-11/11-23/` (git-ignored); scripts in `scratch/` (git-ignored, not committed) |

---

## Appendix A: a halo-model refresher

The halo model describes all matter as sitting in halos, and galaxies as living in halos (reviews: Cooray & Sheth 2002; Asgari, Mead & Heymans 2023, a pedagogical one). It is the simplest way to see why mass weighting does what it does.

**Ingredients.**

| ingredient | symbol | what it is |
|---|---|---|
| halo mass function | $n(M)\,dM$ | the number density of halos of mass $M$ |
| halo bias | $b_h(M)$ | how strongly halos of mass $M$ cluster relative to the matter; it rises steeply above $\sim10^{13}\,M_\odot/h$ |
| density profile | $u(k\,|\,M)$ | the Fourier transform of a halo's mass profile, normalised to 1 at $k\to0$ |
| halo occupation | $\langle N_g\,|\,M\rangle$ | the mean number of sample galaxies per halo: a central (0 or 1) plus satellites, whose number grows with $M$ |

**Two regimes.** Every pair of points is either in the same halo or in different halos, so every power spectrum is a sum
$$
P(k) = P^{1h}(k) + P^{2h}(k).
$$

- **The two-halo term** dominates at large scales (small $k$). It is the clustering of the halos themselves, $P^{2h}_{gm}\approx \bar b_g\,P_{\rm lin}(k)$, where $\bar b_g$ is the galaxy-weighted mean halo bias.
- **The one-halo term** dominates inside halos (large $k$, here $k\gtrsim1\,h/$Mpc). For galaxies × matter,
$$
P^{1h}_{gm}(k) = \int dM\,n(M)\,\frac{\langle N_g|M\rangle}{\bar n_g}\,\frac{M}{\bar\rho}\,u(k|M) .
\tag{A.1}
$$
  Each galaxy contributes the mass of its own halo, so the one-halo cross power grows roughly in proportion to the mean host mass of the sample.

**How weighting enters.** Weighting replaces the occupation by the weighted occupation, $\langle N_g|M\rangle\to\langle wN_g|M\rangle/\langle w\rangle$, in every galaxy term. A weight that rises with $M$:

- raises the two-halo bias $\bar b_g$ (massive halos are more biased);
- raises the one-halo cross term (A.1), which is why $\beta = P_{gm}/P_{mm}$ rose by 25–38 per cent in §8.1;
- changes the shot noise from $1/\bar n$ to $A/N_{\rm eff}$ (§5);
- changes the halo-exclusion term, making the field more sub-Poisson (§6.2).

**Stellar mass and halo mass.** Above a pivot of about $10^{12}\,M_\odot$, stellar mass rises only slowly with halo mass (review: Wechsler & Tinker 2018). Measured slopes:

- about 0.35 for the central galaxy and 0.6 for the total stellar mass of clusters (Kravtsov, Vikhlinin & Meshscheryakov 2018);
- $M_*(<30\,{\rm kpc})\propto M_{500c}^{0.49}$ in TNG (Pillepich et al. 2018).

So $M_*^{2/3}$ is roughly $M_h^{0.23\text{–}0.4}$: a much gentler weighting than the linear halo-mass weighting of the literature. That gentleness is why it moves the effective sample only modestly (the right panel of §8.2) and keeps $N_{\rm eff}/N\approx0.8$.

The relation also has scatter, less than 0.2 dex in $M_*$ at fixed halo mass above the pivot (Wechsler & Tinker 2018). Galaxies of the same $M_*$ live in a range of halo masses, and that scatter is part of the "stochasticity at the low-mass end".

**Galaxy samples in the simulations.** The galaxies are chosen by subhalo abundance matching (SHAM): rank all subhalos by stellar mass and keep the top $N$ that reproduce a target number density. SHAM goes back to Conroy, Wechsler & Kravtsov (2006); the code follows Reddick et al. (2013).

That makes them mostly the central galaxies of the most massive halos, with a minority of satellites. In the LRG-like TNG300-1 sample at $z\approx0.5$, 27.5 per cent of the galaxies share their host with another sample galaxy (`figures/2026-11/11-23/mstar_weighted_host_sharing_TNG300-1_67.txt`). The samples also have an upper cap on host mass, $5\times10^{14}\,M_\odot/h$.

---

## Appendix B: glossary

| symbol or term | meaning |
|---|---|
| $w_i$ | weight of galaxy $i$: $M_*^{2/3}$, $M_*^{2/3}+M_{\min}^{2/3}$, or host mass |
| $M_{\min}$ | mean linear $M_*$ of the objects at or below the 10 per cent quantile of the sample |
| $N_{\rm eff}$ | $(\sum w)^2/\sum w^2$, the effective number of objects (2.4) |
| $a_i$ | expected response (signal per unit amplitude) of galaxy $i$, §2 |
| $A$ | map area |
| $S_w$ | Poisson level of the weighted field, $A/N_{\rm eff}$ (5.2) |
| $g, e, b, m, t$ | galaxies, electrons (ionised gas), all baryons, CDM, total matter |
| $Y_{\alpha\beta}(R)$ | filtered amplitude: field $\alpha$ filtered at $R$, times field $\beta$, averaged over the map. Equal to a stack when $\alpha = g$ (4.2), and to a filter-weighted power spectrum (5.1) |
| $\hat K_R(k)$, $K_R(0)$ | the filter in Fourier space; its value at zero separation |
| response range, $k_{05}$–$k_{95}$ | where the integrand of (5.1) accumulates 5 to 95 per cent of its total |
| $r_{gm}(k)$, $r^{\rm raw}$, $r^{\rm sub}$ | Fourier cross-correlation coefficient; with the shot noise kept; with it subtracted |
| $r^F$ | filtered "coefficient" $Y_{\alpha\beta}/\sqrt{Y_{\alpha\alpha}Y_{\beta\beta}}$, not bounded by 1 |
| $\beta(k)$, $\sigma^2(k)$ | galaxy–matter bias $P_{gm}/P_{mm}$; stochasticity $P_{gg}-P_{gm}^2/P_{mm}$ |
| $\eta(k)$ | gas transfer function $P_{bm}/P_{mm}$ |
| $C$, $C(k)$, $C_F$ | calibration factor $Y_{bm}Y_{gm}/(Y_{mm}Y_{gb})$; its Fourier-space version; its filtered version |
| $W_F$, $M_F$ | window and mediation terms, $C_F = W_FM_F$ (7.3) |
| $r_V$ | correlation of reconstructed and true velocities (data) |
| SHAM | subhalo abundance matching (Appendix A) |
| GLS | generalised least squares: a fit using the full covariance |
| cells | the 4 runs × 2 redshifts of the simulations |
| fiducial samples | LRG-like at $z\approx0.5$ and BGS-like at $z\approx0.26/0.30$ |
| v1 filter (`DSigma`), v2 filter (`DSigma_lensing`) | the published $\Delta\Sigma$-like kSZ filter, used here in the simulations; the lensing-matched filter of the data |
| Round 3A | the cross_corr study (2026-09-27) that introduced $C(k)$ and the split $C_F=W_FM_F$ |
| `ms23`, `ms23f10`, `mh` | the code labels of the three weightings |

---

## References

All checked on their arXiv or INSPIRE records on 2026-11-23 (literature search for this document).

- Akino D. et al. 2022, *HSC-XXL: Baryon budget of the 136 XXL groups and clusters*, PASJ 74, 175 — [arXiv:2111.10080](https://arxiv.org/abs/2111.10080)
- Asgari M., Mead A. J., Heymans C. 2023, *The halo model for cosmology: a pedagogical review*, Open J. Astrophys. 6 — [arXiv:2303.08752](https://arxiv.org/abs/2303.08752)
- Baldauf T., Seljak U., Smith R. E., Hamaus N., Desjacques V. 2013, *Halo stochasticity from exclusion and nonlinear clustering*, PRD 88, 083507 — [arXiv:1305.2917](https://arxiv.org/abs/1305.2917)
- Cai Y.-C., Bernstein G., Sheth R. K. 2011, *Optimal linear reconstruction of dark matter from halo catalogues*, MNRAS 412, 995 — [arXiv:1007.3500](https://arxiv.org/abs/1007.3500)
- Conroy C., Wechsler R. H., Kravtsov A. V. 2006, *Modeling luminosity-dependent galaxy clustering through cosmic time*, ApJ 647, 201 — [arXiv:astro-ph/0512234](https://arxiv.org/abs/astro-ph/0512234)
- Cooray A., Sheth R. 2002, *Halo models of large scale structure*, Phys. Rep. 372, 1 — [arXiv:astro-ph/0206508](https://arxiv.org/abs/astro-ph/0206508)
- Giodini S. et al. 2009, *Stellar and total baryon mass fractions in groups and clusters since redshift 1*, ApJ 703, 982 — [arXiv:0904.0448](https://arxiv.org/abs/0904.0448)
- Ginzburg D., Desjacques V., Chan K. C. 2017, *Shot noise and biased tracers: a new look at the halo model*, PRD 96, 083528 — [arXiv:1706.08738](https://arxiv.org/abs/1706.08738)
- Gonzalez A. H. et al. 2013, *Galaxy cluster baryon fractions revisited*, ApJ 778, 14 — [arXiv:1309.3565](https://arxiv.org/abs/1309.3565)
- Hamaus N., Seljak U., Desjacques V., Smith R. E., Baldauf T. 2010, *Minimizing the stochasticity of halos in large-scale structure surveys*, PRD 82, 043515 — [arXiv:1004.5377](https://arxiv.org/abs/1004.5377)
- Kravtsov A. V., Vikhlinin A. A., Meshscheryakov A. V. 2018, *Stellar mass–halo mass relation and star formation efficiency in high-mass halos*, Astron. Lett. 44, 8 — [arXiv:1401.7329](https://arxiv.org/abs/1401.7329)
- Liu H.-R., Yu Y., Li B. 2021, *Biased tracer reconstruction with halo mass information*, ApJS 254, 4 — [arXiv:2012.11251](https://arxiv.org/abs/2012.11251)
- Pillepich A. et al. 2018, *First results from the IllustrisTNG simulations: the stellar mass content of groups and clusters of galaxies*, MNRAS 475, 648 — [arXiv:1707.03406](https://arxiv.org/abs/1707.03406)
- Qu F. J. et al. 2026, *Precision kinematic Sunyaev-Zel'dovich measurements across halo mass and redshift with DESI DR2 and ACT DR6. I. Luminous red galaxies*, PRD 114, 083540 — [arXiv:2604.19744](https://arxiv.org/abs/2604.19744)
- Reddick R. M., Wechsler R. H., Tinker J. L., Behroozi P. S. 2013, *The connection between galaxies and dark matter structures in the local universe*, ApJ 771, 30 — [arXiv:1207.2160](https://arxiv.org/abs/1207.2160)
- Schaan E. et al. 2016, *Evidence for the kinematic Sunyaev-Zel'dovich effect with ACTPol and velocity reconstruction from BOSS*, PRD 93, 082002 — [arXiv:1510.06442](https://arxiv.org/abs/1510.06442)
- Schaan E. et al. 2021, *Atacama Cosmology Telescope: Combined kinematic and thermal Sunyaev-Zel'dovich measurements from BOSS CMASS and LOWZ halos*, PRD 103, 063513 — [arXiv:2009.05557](https://arxiv.org/abs/2009.05557)
- Seljak U., Hamaus N., Desjacques V. 2009, *How to suppress the shot noise in galaxy surveys*, PRL 103, 091303 — [arXiv:0904.2963](https://arxiv.org/abs/0904.2963)
- Wechsler R. H., Tinker J. L. 2018, *The connection between galaxies and their dark matter halos*, ARA&A 56, 435 — [arXiv:1804.03097](https://arxiv.org/abs/1804.03097)

**Related, not cited above.**

- Other halo-weighting papers: Hamaus, Seljak & Desjacques 2012 (two tracers in redshift space), [arXiv:1207.1102](https://arxiv.org/abs/1207.1102); Smith & Marian 2015, [arXiv:1503.06830](https://arxiv.org/abs/1503.06830), which finds that the weights maximising the SNR on the galaxy power spectrum do not depend explicitly on luminosity (a different objective from ours).
- Recent DESI × ACT kSZ papers: Ried Guachalla et al. 2025, [arXiv:2503.19870](https://arxiv.org/abs/2503.19870); Hadzhiyska et al. 2026, [arXiv:2604.19745](https://arxiv.org/abs/2604.19745). They bin by stellar mass, but no weighting was found in their abstracts.
- Partial reads: the search read only parts of Schaan et al. (2021) and Qu et al. (2026), and the abstracts of the rest.
