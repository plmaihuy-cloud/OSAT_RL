# Mission-risk nonidentifiability in fixed-budget reset screening: equivalence families and exposure diversification

## Abstract

Binary screening observations may not identify the mission risk of accepted items when reset effects are uncertain. We construct a reset-specific equivalence family linking an age-retaining Weibull population to a healthy–exponential–rejuvenated-Weibull mixture, classify its bias direction, and show a zero-overhead identification failure inside an expanded catalog. Established optimization and confidence methods quantify the consequences. A frozen finite-grid protocol evaluates 90 in-catalog and 12 assumption-violating worlds at three batch sizes, with 10,000 replications per configuration. Raw counts are retained. In one near-threshold configuration at base size 100,000, Clopper–Pearson inference yields correct-rejection rates of 0.22% for unit-overhead split audits, 85.57% for varied exposure, and 99.81% for direct mission follow-up. Across the grid, varied exposure can also underperform split audits. Dependence or wrong component laws can sharply reduce interval coverage. These results distinguish structural identification, finite-sample precision and model adequacy. They establish conditional behavior on declared mathematical models, not industrial prevalence, universal design superiority, or priority over all related reliability-demonstration work.

**Keywords:** acceptance testing; mission reliability; partial identification; reset uncertainty; experimental design; model misspecification

# 1. Introduction

Acceptance testing observes behavior under one exposure history, while a release decision concerns behavior under another. The extrapolation depends on the population composition, failure law and effect of reset. Repeating a screening procedure reduces sampling error but cannot necessarily resolve an ambiguity in that extrapolation.

Mission-oriented screening of heterogeneous populations is established [1]. Model-discriminating experimental design [2], linear-fractional optimization [3], concentration inequalities [4] and virtual-age models [5] provide the main tools used here. Identifiability of latent-class models also has a substantial literature [6], and parameter uncertainty has long been considered in Bayesian burn-in optimization [7]. Integrated degradation-based burn-in and maintenance already combine population heterogeneity with safety constraints [8]. Varying test duration to improve reliability discrimination is also established [9]. Our problem must therefore be distinguished from introducing uncertainty-aware screening, exposure-duration planning, a generic identifiability criterion or a new optimization algorithm.

We study a restricted observation protocol: independently sampled items yield one binary verdict under each assigned screening schedule. These marginal batch observations differ from the richer joint observations used in many latent-structure identification results [6]. Our counterexamples do not contradict generic-identifiability results for those models. Nor does constructing an observationally equivalent pair establish how frequently such pairs occur in practice.

A recent public archive [10] describes partial identification and error-controlled reliability demonstration under uncertain failure mechanisms. That broad motivation is therefore not claimed as new. Its accompanying manuscript remains incompletely compared; the proposed distinction is the reset-specific construction.

The contribution is a reset-specific equivalence family, its direction of mission-risk bias, a zero-overhead nonidentifiability regime, and an explicit demonstration of when exposure diversification restores identification in an expanded catalog. Established optimization and confidence constructions quantify the consequences. Table 1 separates the ingredients from the restricted contribution. We make no claim of priority for generic partial identification, rival-model testing or statistical risk control.

: Focused novelty audit; this is not an exhaustive review.

| Established foundation | Already available | Restricted role here |
|---|---|---|
| Mission-oriented burn-in [1,7,8] | Reliability and cost objectives under heterogeneity and uncertainty | Defines the decision target; not claimed as new |
| Exposure-duration planning [9] | Changing test time can improve discrimination | Checks identification in the specified reset catalog |
| Discriminating designs [2] | Choose experiments to separate rival models | Supplies a heuristic comparator |
| Linear-fractional programming [3] | Optimize ratios over linear constraints | Computes catalog-conditional bounds |
| Concentration bounds [4] | Finite-sample probability inequalities | Controls the declared independent batches |
| Virtual age [5] | Models between minimal and perfect repair | Represents reset assumptions abstractly |
| Latent identifiability [6] | Distinguishes identifiable and ambiguous latent structures | Motivates the observation-specific reset analysis |

# 2. Observation and decision model

Let w contain the proportions of K latent component classes, with nonnegative entries summing to one. For audit j, let $a_{jk}$ be the known probability that class k passes. Each audit batch contains independently sampled items from the same population; an item contributes one binary pass/fail verdict. Audit batches are independent. The component laws and reset effects are assumed known within the declared catalog; their estimation from physical data is outside this study.

For a fixed target acceptance screen, let $s_k$ be its pass probability and $f_k$ the conditional probability of a subsequent mission failure among class-k survivors. Defining $b_k$=$s_k$ $f_k$ gives the accepted-population mission risk below. Any dependence between screening and mission within a class must already be represented in $f_k$. In the numerical examples, deterministic class hazards and the stated reset rule make this calculation explicit.

$$
p_j(w)=a_j^\top w,\qquad R(w)=\frac{b^\top w}{s^\top w}.
$$

Given pass-probability intervals [$l_j$,$u_j$], define the compatible population set and its risk range. A positive denominator is required throughout. In the experiments every target-screen pass probability is at least one half, preventing a zero-yield interpretation.

$$
\begin{aligned}
\mathcal W(D)&=\{w\ge0:\mathbf1^\top w=1,\ l_j\le a_j^\top w\le u_j\ \forall j\},\\
L(D)&=\min_{w\in\mathcal W(D)}R(w),\\
U(D)&=\max_{w\in\mathcal W(D)}R(w).
\end{aligned}
$$

Support for a declared risk threshold $\varepsilon$ requires U(D)<$\varepsilon$; evidence of exceeding it requires L(D)>$\varepsilon$. Otherwise the decision remains unresolved. An empty compatible set is reported as model–data incompatibility and is never treated as support. The strict inequalities are conservative at the boundary; the code adds a 10⁻¹² numerical margin.

For general K, the risk endpoints follow from the Charnes–Cooper transformation [3]: put z=w/($s^\top w$), t=1/($s^\top w$), impose $s^\top z=1$, $\mathbf{1}^\top z=t$, z≥0, t≥0 and $l_j$ t≤$a_j^\top z$≤$u_j$ t, then minimize or maximize $b^\top z$. The retained benchmark uses three classes; Section 6.2 expands the catalog to four. In the three-class case, eliminating the healthy-class weight leaves a two-dimensional simplex, which is intersected with confidence half-planes. A positive-denominator linear-fractional function attains an extremum at a polygon vertex. Thus no mixture grid is used to estimate the bounds.

# 3. Identification and two-stage inference

With exact pass probabilities q, write M as the matrix with rows 1ᵀ and the observed $a_j^\top$. Suppose a strictly positive mixture $w_0$ satisfies M$w_0$=(1,qᵀ)ᵀ and set $R_0$=R($w_0$). Risk is constant over the compatible fiber if and only if b−$R_0$s belongs to the row space of M. Full identification of every mixture weight is sufficient but unnecessary. Conversely, a null-space direction v with (b−$R_0$s)ᵀv≠0 changes risk without changing any observed pass probability. Appendix A proves this elementary criterion. At boundary mixtures the corresponding feasible face must be used; the interior version is not asserted there.

For the implemented two-stage procedure, allocate $\alpha$/2 to each of two independent batches. An audit with n observations and k passes receives the clipped interval k/n±h, where h is defined below [4]. Stage one uses the target continuous screen. The next audit is selected from the first-stage feasible polygon. Conditional on the first-stage data, stage two uses fresh items and a fixed batch size. Hoeffding's bound therefore applies conditionally to whichever audit was selected. A union bound gives at least 1−$\alpha$ probability that the true mixture remains in both bands, provided it belongs to the catalog and the batch assumptions hold. On that event its risk lies between the optimized endpoints. A false support decision for a risk above $\varepsilon$ consequently has probability at most $\alpha$. This is not a distribution-free guarantee against an omitted mechanism.

$$
h(n,\delta)=\sqrt{\frac{\log(2/\delta)}{2n}},\qquad \delta=\alpha/2.
$$

The audit heuristic takes the risk-minimizing and risk-maximizing mixtures in the first-stage polygon and chooses the candidate with the greatest absolute difference between their predicted pass probabilities. Ties favor the smaller session count. This is a witness-separation heuristic, not a proven minimax or sample-optimal design. There is no repeated optional stopping, no reuse of second-stage data to select its audit, and no claim that these fixed-batch intervals support unrestricted sequential monitoring.

# 4. Synthetic experiment

The catalog contains a healthy class H with no failures over the declared horizon, an exponential class E with cumulative hazard $\Lambda_E(t)=\log(2)t/60$, and a Weibull class W with $\Lambda_W(t)=\log(2)(t/60)^2$. Both fault-capable classes pass a continuous 60-unit target screen with probability one half. Under a full reset before a 120-unit mission their failure probabilities are 0.75 and 0.9375. The healthy class is an idealized finite-horizon reference, not an assertion about actual equipment.

Let $\pi$ be the fraction of fault-capable items and $\theta$ the Weibull fraction among them. The mixture is (1−$\pi$,$\pi$(1−$\theta$),$\pi$$\theta$). All $\theta$ values have the same continuous-screen pass probability 1−$\pi$/2, while their mission risks differ as follows.

$$
R(\pi,\theta)=\frac{\pi(0.375+0.09375\theta)}{1-\pi/2}.
$$

Audit candidates use m∈{2,4,8,12} equal sessions within 60 planned time units, including one unit for each of m−1 resets. Each session lasts (61−m)/m. Under full resetting, E survives all active exposure with probability exp[−log(2)(61−m)/60]; W survives with probability exp[−log(2)(61−m)²/(3600m)]. The resets change the diagnostic exposure, not the target-screen or mission definitions.

We evaluate $\pi$∈{0.05,0.20,0.40}, $\theta$∈{0,0.25,0.50,0.75,1}, and n∈{1,000,10,000,100,000} per screening stage: 45 configurations with 1,000 replications each. Thresholds are fixed per prevalence at R($\pi$,0.5), deliberately placing the unknown mixture on both sides of a decision boundary. They are benchmark settings, not estimates of acceptable industrial risk. Each replication shares random numbers across comparison policies to reduce comparison noise.

Seven policies are included: repeat the continuous screen and pool the two batches; fixed two-session audit; fixed twelve-session audit; randomly select an audit; witness-selected audit; a projected two-moment point estimate using the selected audit; and direct mission follow-up. Every policy has a maximum planned-time allowance of 120n units. Direct follow-up enrolls floor(2n/3) fresh items, reserving 60 screen units and 120 mission units per enrolled item. Mission failures are observed only among screen survivors and receive a 95% Hoeffding interval conditional on the survivor count. No credit is taken for early stopping or unused mission reservations. This makes the direct comparator conservative in time consumption; it is not an optimized allocation policy.

The retained benchmark uses reproducible aggregate binomial counts in JavaScript binary64. Nine structural checks and comparisons with saved reference summaries test its implementation. Its 315,000 policy evaluations reuse observations across policies and are not independent configurations. Section 6.3 adds a separate Python experiment. Source, seed rules and all reference results are supplied.

![Equal continuous-screen pass probability does not determine mission risk. For prevalence 0.20, all mixtures pass with probability 0.90, whereas conditional mission risk crosses the illustrative 9.375% threshold. Curves are analytic model values.](figures/fig1_pass_equivalence.png){width=95%}

# 5. Results

At $\pi$=0.20, exact knowledge of the continuous-screen pass probability 0.90 identifies the risk interval [1/12,5/48], or [8.3333%,10.4167%]. The 9.375% threshold lies inside it. Thus even unlimited observations from this unchanged screen do not determine the decision. Repeating the same screen produced no resolved decisions at n=100,000 in the five mixture settings shown in Table 2.

Table 2 reports the proportion of all runs producing either support or rejection; unresolved and incompatible outcomes do not count as resolved decisions. Each entry uses 1,000 replications and a maximum planned-time budget of 12,000,000 units. At $\theta$=0.5, true risk equals the threshold and non-resolution is expected from the conservative decision rule.

: Resolved-decision proportions in the retained Monte Carlo benchmark.

| Fault-mixture fraction $\theta$ | Repeat | Fixed 2 | Fixed 12 | Selected audit | Direct follow-up |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0% | 83.2% | 100.0% | 100.0% | 100.0% |
| 0.25 | 0.0% | 0.2% | 10.7% | 10.7% | 37.1% |
| 0.5 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 0.75 | 0.0% | 0.1% | 7.0% | 7.0% | 40.1% |
| 1 | 0.0% | 82.7% | 100.0% | 100.0% | 100.0% |

At the largest n, witness selection chose twelve sessions in every replication and matched fixed12 exactly. At lower n it sometimes selected other schedules and produced slightly different interval widths, but its decision-resolution rates equaled fixed12 across all 45 configurations. The experiment therefore provides no evidence of improved resolution from adaptive selection over this strong fixed comparator. At $\pi$=0.20 and $\theta$=0.5, the selected-audit mean width was 0.0133849 versus 0.0180330 for fixed2; the paired difference was −0.00464811 with Monte Carlo standard error 2.45×10⁻⁷. That improvement over fixed2 must not be presented as improvement over fixed12.

Direct follow-up resolved 37.1% versus 10.7% of decisions at $\theta$=0.25, and 40.1% versus 7.0% at $\theta$=0.75. These comparisons concern this catalog, horizon, cost convention and confidence construction. They show why direct measurement of the target outcome is an essential comparator; they do not prove its universal dominance.

Across the 45 in-model configurations, the six interval procedures had empirical coverage of at least 99.5% and no observed false support. These conservative results are compatible with a 95% guarantee but do not establish zero error. For one configuration with zero errors in 1,000 independent replications, the one-sided 95% binomial upper limit is approximately 0.299%. Correlated policy records must not be pooled as independent trials. The point-estimate comparator, which always decides and has no confidence interval, falsely supported the unsafe population in 44.1% of runs at n=1,000, $\pi$=0.05 and $\theta$=0.75.

![Resolved decisions in 1,000 replications per configuration, prevalence 0.20 and stage size 100,000. The selected and fixed-twelve policies coincide. Bars are pointwise 95% Clopper–Pearson intervals [11] for Monte Carlo proportions, not simultaneous or paired-comparison intervals. Lines connect the evaluated settings, not a universal frontier.](figures/fig2_resolution.png){width=90%}

# 6. An omitted reset mechanism

The stress population contains 80% H and 20% W items whose age is retained across resets, while inference still assumes full resetting. This retained-age convention is an explicit model choice inspired by virtual-age descriptions [5], not an experimentally established property of any controller. Target-screen survivors enter the mission at age 60; W's mission-failure probability is 1−2⁻⁸. The true accepted-population risk is 11.067708%, above the 9.375% threshold.

For the twelve-session audit, the E, full-reset W and age-retaining W pass probabilities are 0.5677522, 0.9622084 and 0.6298392, respectively. The stress population's audit pass probability is 0.92596785, and its continuous-screen pass probability remains 0.90. A different, strictly positive population within the assumed catalog reproduces both values exactly. Its fault-capable fraction is 0.20 and its within-fault Weibull fraction is 0.15739905, giving a fitted mission risk of only 8.661248%.

The two populations have identical binomial observation laws under these two tests but opposite threshold decisions. No increase in these two sample sizes can distinguish them. In the stress simulation, coverage fell from 100% at n=1,000 to 24.2% at n=10,000 and 0% at n=100,000. At the last setting, 661/1,000 runs falsely supported the unsafe population, and none produced an incompatibility warning. This does not contradict the in-catalog theorem: its premise was deliberately violated. It demonstrates why a nonempty confidence set and a narrower interval do not validate the reset mechanism.

![Increasing sample size can intensify a wrong-catalog conclusion. Coverage and false-support percentages are retained Monte Carlo summaries, with pointwise 95% Clopper–Pearson intervals [11]. They are not measurements from equipment.](figures/fig3_misspecification.png){width=85%}

## 6.1 An equivalence family and the direction of bias

**Proposition 1.** Let a continuous target screen have duration $B>0$. Define exponential and Weibull cumulative hazards by $\lambda t/B$ and $\lambda(t/B)^\beta$, with $\lambda>0$ and $\beta>0$, $\beta\ne1$. A healthy class has zero hazard over the declared horizon. An audit has $m\ge2$ equal sessions, reset overhead $c\ge0$ and total active exposure $T=B-c(m-1)>0$. Put $x=T/B$, and define

$$
\begin{aligned}
A&=\exp(-\lambda x),&
C&=\exp(-\lambda x^\beta),&
D&=\exp(-\lambda m^{1-\beta}x^\beta),\\
\theta^\star&=(C-A)/(D-A).
\end{aligned}
$$

A population with healthy proportion $1-\pi$ and age-retaining Weibull proportion $\pi$, for $0<\pi<1$, has the same target-screen and audit pass probabilities as a full-reset population with proportions $1-\pi$, $\pi(1-\theta^\star)$ and $\pi\theta^\star$ in the healthy, exponential and Weibull classes. The fitted proportion satisfies $0\le\theta^\star\le1$. For any positive mission duration, true mission risk exceeds fitted risk when $\beta>1$ and is lower when $0<\beta<1$. Thus the omission need not always cause optimistic risk estimates; its direction depends on the hazard regime. At $\beta=1$ the constructed fault laws coincide. This does not assert identification of arbitrary exponential mixtures.

For $\beta>1$, $A\le C\le D$ because $0<x\le1$; for $\beta<1$ the ordering reverses. The fitted audit survival is exactly $(1-\theta^\star)A+\theta^\star D=C$. All fault classes survive the target with probability $\exp(-\lambda)$. Writing $y=L/B>0$, mission cumulative hazards are $\lambda y$, $\lambda y^\beta$ and $\lambda[(1+y)^\beta-1]$. The last exceeds both others for $\beta>1$ and is smaller than both for $\beta<1$. For the difference from the exponential hazard, differentiate $(1+y)^\beta-1-y$; for the difference from the rejuvenated hazard, differentiate $(1+y)^\beta-1-y^\beta$. Both derivatives have the sign of $\beta-1$ for $y>0$, and both differences vanish at zero. The common fault-capable survivor fraction is $\pi e^{-\lambda}/(1-\pi+\pi e^{-\lambda})>0$, so the strict ordering carries to population mission risk. This proves the proposition without a numerical search.

The parameter grid evaluates eight shape values, three calibration hazards, six mission ratios, four session counts, five overhead ratios and five prevalences: 14,400 combinations. Maximum audit-probability residual is $1.12\times10^{-16}$, and every signed risk gap agrees with Proposition 1. The smallest absolute gap is $2.82\times10^{-12}$: formal nonidentifiability can have negligible practical importance. The grid is a numerical check of the proof, not evidence about industrial occurrence.

**Corollary 1.** Fix one target screen and one audit satisfying Proposition 1, and choose a threshold strictly between the two mission risks. Their independent binary observation laws coincide for all sample sizes. If a procedure controls false support for the unsafe population by $\alpha_s$ and false rejection for the safe population by $\alpha_r$, its unresolved-or-incompatible probability under that common law is at least $1-\alpha_s-\alpha_r$. With both errors bounded by 0.05, at most 10% of runs can be resolved. This follows because the common support and rejection probabilities are bounded by the respective errors. The corollary does not apply when only false support is controlled: always rejecting is then a trivial counterexample.

## 6.2 Correcting the catalog and diversifying exposure

A model-omission example alone would leave open whether adding the missing class solves the problem. We therefore expand the catalog to H, E, full-reset W and age-retaining W. Component laws remain specified and only weights are unknown. With zero reset overhead and total active exposure fixed at $B$, E and age-retaining W both have pass probability $\exp(-\lambda)$ for every partition. No number of such split-only marginal tests separates their weights. For the stress example the exact risk range is [8.3333%,11.0677%], a 2.7344-percentage-point ambiguity that persists without sampling error. This is nonidentifiability inside a correctly expanded catalog.

A continuous 30-unit exposure supplies a different contrast. We compare three three-audit programs in Table 3. The first two use batches $[n,n,n]$; the diversified program uses $[n,n,2n]$, giving the same planned time $180n$ in all three. This is a different, larger budget than the two-stage benchmark's $120n$ and must not be interpreted as a free improvement to that benchmark. The diversified program also enrolls $4n$ rather than $3n$ items: equal exposure time does not imply equal financial cost when item preparation has a nonzero cost.

Risk limits in Table 3 use population-centered simultaneous Hoeffding bands at base size $n=100,000$. They are not Monte Carlo rejection probabilities.

: Expanded-catalog identification and deterministic planning bounds.

| Audit program | Matrix rank | Condition number | Lower risk bound (%) | Exact risk range (%) |
|---|---:|---:|---:|---|
| Split-only, zero overhead | 3 | Infinite | 7.8828 | [8.3333, 11.0677] |
| Split-only, unit overhead | 4 | 195.8 | 8.0855 | [11.0677, 11.0677] |
| Varied exposure, zero overhead | 4 | 41.35 | 9.9594 | [11.0677, 11.0677] |

The split-only programs use the target and two- and twelve-session audits; the diversified program uses the target, a twelve-session audit and a continuous half-duration audit. Ranks and unweighted two-norm condition numbers refer to the matrix containing normalization and the three pass-probability rows. Condition numbers depend on scaling and are not Fisher-information measures or universal design-efficiency indices. Rank four alone does not ensure a useful finite-sample decision: the unit-overhead program remains unresolved at the displayed size.

![Expanded-catalog planning bounds at equal planned time 180n. The split-only zero-overhead width approaches a positive floor; the diversified program has a lower bound above the 9.375% threshold at the displayed base size 100,000. Bands are centered at population probabilities and are not power estimates from sampled outcomes.](figures/fig4_design_identification.png){width=95%}

As an interval-construction sensitivity check, simultaneous Clopper–Pearson intervals [11] at rounded expected counts give lower limits 8.1246%, 9.2836% and 10.6203% for the three programs at base size 100,000. The first two remain unresolved; the diversified program rejects. These representative count outcomes are not coverage or power experiments. The exact structural ambiguity is independent of interval choice. All 15 finite-size Hoeffding endpoint pairs were checked by independent enumeration of active-constraint vertices; maximum discrepancy from the linear-program transformation was $1.39\times10^{-16}$. Neither calculation establishes an optimal allocation rule.

## 6.3 Sampled validation and assumption stress

The preceding population-centered calculations are planning illustrations. A separate, locally frozen protocol now samples 90 in-catalog worlds: Weibull shape in {0.7,1,1.2,2,3}, calibration hazard in {0.35,log(2),1.2}, mission-to-screen ratio in {0.5,2}, and three declared mixtures. Twelve stress worlds introduce intermediate reset retention, beta-binomial batch correlation, or wrong component laws. At each of three base sizes, 10,000 replications use ten distinct seed blocks. All integer count arrays are retained. The 3.06 million configuration-replications yield 21.42 million policy-interval evaluations; reused intervals and thresholds are not independent experiments.

Three screening programs use both Hoeffding and simultaneous Clopper–Pearson bands. Direct mission follow-up receives a 95% Clopper–Pearson interval and the same planned exposure-time budget. Thresholds are fixed at true risk minus 0.005, true risk, and true risk plus 0.005 before sampling. They define controlled benchmark difficulties, not engineering acceptance limits.

: Correct-rejection percentages in the declared retained-age configuration; 10,000 replications per entry.

| Base n | Split, zero overhead | Split, unit overhead | Varied exposure | Direct mission |
|---:|---:|---:|---:|---:|
| 1,000 | 0.01 | 0.01 | 0.41 | 6.54 |
| 10,000 | 0.00 | 0.02 | 4.99 | 33.05 |
| 100,000 | 0.00 | 0.22 | 85.57 | 99.81 |

Table 4 uses Clopper–Pearson inference, true risk 11.0677% and threshold 10.5677%. At n=100,000, the varied-exposure proportion has a pointwise Monte Carlo interval [84.87%,86.25%], versus [99.70%,99.89%] for direct follow-up. Hoeffding varied-exposure inference resolves none at that setting: interval conservatism materially affects the comparison.

![Sampled correct-rejection proportions for Table 4, with pointwise 95% binomial Monte Carlo intervals. These are sampled outcomes, unlike Figure 4.](figures/fig5_sampled_power.png){width=90%}

Across 180 in-catalog case–threshold contrasts at n=100,000, varied-exposure Clopper–Pearson inference differs from unit-overhead split inference by -9.10 to +99.90 percentage points. It differs from direct follow-up by -97.56 to +0.06 points. Thus neither diversified screening nor the proposed heuristic is universally superior. A separate bounded-difference calculation gives simultaneous 95% Monte Carlo limits of plus or minus 4.88 points over all 3,672 declared paired contrasts; small apparent advantages must not be promoted as discoveries.

![Paired correct-decision differences over the declared finite grid, two threshold sides and n=100,000. Dots are specified configurations, not draws from an industrial population; bars mark within-grid medians.](figures/fig6_grid_contrasts.png){width=95%}

In-catalog empirical coverage ranges from 94.41% to 100%; the lowest value is a Monte Carlo realization and is not a proof that exact nominal coverage fails. Bonferroni simultaneous Monte Carlo upper limits for all 3,780 in-catalog false-support rows remain below 3.67%. These finite-grid checks do not replace the model-conditional probability argument. Across 1,224 sampled endpoint pairs, independent LP and vertex calculations agree within 6.25e-16.

At n=100,000, varied-exposure Clopper–Pearson coverage falls to 5.50% in a partial-reset stress world and 2.93% under wrong component laws. Under batch correlation, direct-follow-up coverage can fall to 4.93% and false support can reach 44.69%. These failures preserve the distinction between more precise inference and validated assumptions.

![Worst observed coverage and false support across the explicitly specified stress worlds within each category, using Clopper–Pearson inference. The maxima and minima summarize this finite stress grid, not an estimated frequency of industrial failures.](figures/fig7_assumption_stress.png){width=95%}

# 7. Discussion and conclusion

The strongest defensible claim is a reset-specific observation-design limitation, not a new generic inference method. Proposition 1 replaces an isolated numerical example by a family and classifies the bias direction. The zero-overhead result also shows that a correctly expanded catalog can remain insufficient. Exposure diversification resolves that ambiguity in the examined four-class catalog, while rank and finite-sample precision remain distinct.

Calibrating competing laws to the same target-screen survival proves a failure of uniform inference, not typical industrial nonidentifiability. Richer observations [6] may identify the mixture. Priors can favor one explanation, but identical likelihoods remain indistinguishable from these observations alone. This does not invalidate prior-based decisions.

Direct mission follow-up remains a necessary comparator when feasible. The retained experiment gives it more resolved decisions than selected screening in two near-threshold configurations. The selected heuristic adds no decision-resolution benefit over fixed12 across the 45 configurations. Accordingly, neither adaptive superiority nor a general sample-efficiency improvement is claimed. Conservative Hoeffding bands, the simplified cost convention, and the chosen component catalog limit quantitative conclusions.

The healthy class is an idealized finite-horizon reference. Known component laws, independent item sampling and binary verdicts exclude unknown continuous hazard families, dependence within lots, imperfect detection and unobserved environments. Diversification identifies weights in the specified four-class catalog; it does not validate that catalog against arbitrary omitted mechanisms. Many grid gaps are too small to matter operationally. No equipment data are needed for the algebraic counterexamples, but physical-reliability claims or estimates of industrial prevalence require separate evidence.

Pass-rate precision, risk identification and model adequacy therefore require separate checks. Before collecting more repetitions, assess whether allowed exposures can distinguish populations that imply opposite decisions. When they cannot, either change the observation design, justify additional model restrictions, directly observe the mission outcome, or retain an unresolved decision. The present results establish those alternatives within the stated models and observation protocol, without claiming a universally best screening procedure.

# Appendix A. Proofs and exact checks

## A1. Vertex endpoint property

Any point of a nonempty compact polytope is a convex combination of its vertices $v_i$, with weights $\lambda_i$. When $s^\top v_i$>0, R(Σ$\lambda_i$ $v_i$) is the weighted average of R($v_i$), using normalized weights $\lambda_i$ $s^\top v_i$. Its value lies between the smallest and largest vertex risks. Therefore polygon-vertex evaluation gives the sharp endpoints for the three-class feasible set, up to floating-point arithmetic.

## A2. Fiber identification criterion

Let d=b−$R_0$s. Since R($w_0$)=$R_0$, $d^\top w_0$=0. If d belongs to the row space of M, every compatible w satisfies dᵀ(w−$w_0$)=0, so $d^\top w$=0 and R(w)=$R_0$. Conversely, if d is outside the row space, some v in null(M) has $d^\top v$≠0. Strict positivity of $w_0$ permits $w_0$±tv for sufficiently small positive t. Both mixtures are feasible, preserve the observations and normalization, but their risk differences from $R_0$ have opposite signs because the denominators remain positive. Hence risk is not identified. The proof requires an interior mixture or its correctly restricted feasible face.

## A3. Two-stage error control

Let $E_1$ denote coverage of the first batch's pass probability and $E_2$ coverage of the second batch's selected-audit probability. Hoeffding's inequality gives P($E_1$ᶜ)≤$\alpha$/2. Fresh sampling after audit selection gives P($E_2$ᶜ | D₁)≤$\alpha$/2 for every first-stage history under the stated model. Averaging over D₁ and taking a union bound gives P($E_1$∩$E_2$)≥1−$\alpha$. If the catalog is correct, the true mixture then belongs to the feasible set, so L≤R≤U. A support verdict with R>$\varepsilon$ implies a coverage failure and has probability at most $\alpha$. This is control for the declared two-stage procedure, not an anytime-valid sequence.

## A4. Exact baseline range

For a continuous-screen pass probability of 0.90, $w_E$+$w_W$=0.20. The numerator 0.375$w_E$+0.46875$w_W$ ranges from 0.075 to 0.09375, while the denominator is 0.90. Thus the endpoints are 1/12 and 5/48. No number of repetitions of that identical binary screen changes this exact range.


# Statements and Declarations

## Ethical considerations
This mathematical and computational study used synthetic data only. It involved no human participants, personal data, animals or physical equipment experiments.

## Consent to participate
Not applicable.

## Consent for publication
Not applicable.

## Funding
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Declaration of conflicting interest
The author declared no potential conflicts of interest with respect to the research, authorship, and/or publication of this article.

## Data availability
The executable source, synthetic reference summaries and reproduction instructions are supplied as supplementary material. The observed data are simulated binomial counts, not controller or EtherCAT measurements.

## Use of AI assistance
ChatGPT assisted with literature retrieval, mathematical exposition, code development, numerical execution and manuscript drafting. The retained Monte Carlo code was executed and checked against its reference summaries on GitHub Actions. The equivalence-family extension and a separate 102-world Monte Carlo experiment were executed in Python. Population-centered planning bounds are distinguished from sampled validation. Raw count arrays and audit records are supplied. Responsibility for the final manuscript and its scientific claims rests with the human author.

# References

1. Ling X, Yin R, Wang L. Optimal burn-in for minimally repaired components from n subpopulations. *Proceedings of the Institution of Mechanical Engineers, Part O: Journal of Risk and Reliability*. 2025;239(1):31–40. 

<https://doi.org/10.1177/1748006X231223280>

2. Atkinson AC, Fedorov VV. The design of experiments for discriminating between two rival models. *Biometrika*. 1975;62(1):57–70. 

<https://doi.org/10.1093/biomet/62.1.57>

3. Charnes A, Cooper WW. Programming with linear fractional functionals. *Naval Research Logistics Quarterly*. 1962;9(3–4):181–186. 

<https://doi.org/10.1002/nav.3800090303>

4. Hoeffding W. Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association*. 1963;58(301):13–30. 

<https://doi.org/10.1080/01621459.1963.10500830>

5. Kijima M. Some results for repairable systems with general repair. *Journal of Applied Probability*. 1989;26(1):89–102. 

<https://doi.org/10.2307/3214319>

6. Allman ES, Matias C, Rhodes JA. Identifiability of parameters in latent structure models with many observed variables. *Annals of Statistics*. 2009;37(6A):3099–3132.

<https://doi.org/10.1214/09-AOS689>

7. Perlstein D, Jarvis WH, Mazzuchi TA. Bayesian calculation of cost optimal burn-in test durations for mixed exponential populations. *Reliability Engineering & System Safety*. 2001;72(3):265–273.

<https://doi.org/10.1016/S0951-8320(01)00025-4>

8. Safaei F, Taghipour S. Integrated degradation-based burn-in and maintenance model for heterogeneous and highly reliable items. *Reliability Engineering & System Safety*. 2024;244:109942.

<https://doi.org/10.1016/j.ress.2024.109942>

9. NIST/SEMATECH. Lognormal or Weibull tests. *e-Handbook of Statistical Methods*, Section 8.3.1.2. Accessed 26 December 2026.

<https://itl.nist.gov/div898/handbook/apr/section3/apr312.htm>

10. Nafisah IA, Manshi T, Kayid M. Data and computational code for: Limits and benefits of accelerated testing for minimax reliability demonstration under uncertain mixtures of failure mechanisms. *Mendeley Data*. 2026;V1.

<https://doi.org/10.17632/43whfyhkxd.1>

11. Clopper CJ, Pearson ES. The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*. 1934;26(4):404–413.

<https://doi.org/10.1093/biomet/26.4.404>
