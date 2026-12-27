# Pass-rate equivalence and mission-risk bounds in reset-based acceptance testing

## Abstract

Acceptance-test pass rates can leave post-screen mission risk unidentified even when sampling error is negligible. We examine this limitation in finite mixtures with known component laws and uncertain mixture weights. Compatible pass-probability intervals define a convex population set, over which conditional mission-risk bounds are computed. A two-stage construction permits a data-selected audit while controlling false support under a correctly specified model catalog. Experiments cover 45 synthetic configurations, seven comparison policies and 1,000 replications per configuration. At the largest sample size, a witness-selected audit matches a fixed twelve-session audit; direct mission follow-up resolves more near-threshold decisions in two examined configurations under the same maximum planned-time budget. Deliberately omitting an age-retaining mechanism causes 661 of 1,000 runs to support a population whose risk exceeds the threshold. An exact observational-equivalence construction explains why larger samples cannot repair that misspecification. The results identify the limits of screening-based extrapolation and support explicit abstention when evidence or model coverage is insufficient. They do not establish hardware reliability or superiority of adaptive audit selection.

**Keywords:** acceptance testing; mission reliability; partial identification; reset uncertainty; experimental design; model misspecification

# 1. Introduction

A passed acceptance test is an observation under a particular exposure history. The decision to release a population concerns its behavior under another exposure history. Equating the two requires assumptions about failure mechanisms, population heterogeneity and the effect of resets. More repetitions of an unchanged screening procedure reduce sampling error but do not necessarily identify the quantity used in the release decision.

Mission-oriented screening is an established subject. Ling, Yin and Wang [1] optimize burn-in settings for heterogeneous, minimally repaired populations using cost and mission-success objectives. Their repair-count policy differs from the first-failure rejection considered here. Their work rules out claiming that a mission objective alone is a methodological contribution. Likewise, selecting observations to distinguish competing models is a long-established experimental-design problem [2].

This study asks a narrower question: what post-screen mission-risk conclusions are supported by binary acceptance observations when population composition is unknown, and how sensitive are those conclusions to the assumed reset law? We express this as a finite-mixture inverse problem. Standard linear-fractional optimization [3] and bounded-sample concentration [4] supply the computational and statistical tools. Virtual-age modeling supplies an established representation of reset effects [5]. These ingredients are not claimed as new.

The contribution is a reproducible analysis of inferential limits: sharp risk bounds under screening-equivalent populations; a condition distinguishing risk identification from parameter identification; a two-stage audit implementation with an explicit model-conditional guarantee; strong fixed-design and direct-follow-up comparators; and an exact cross-catalog observational alias that produces misleading risk support. The numerical study is deliberately small enough for its structural conclusions to be checked analytically. It neither estimates an industrial controller's reliability nor establishes a generally superior audit algorithm.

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

For general K, the risk endpoints follow from the Charnes–Cooper transformation [3]: put z=w/($s^\top w$), t=1/($s^\top w$), impose $s^\top z=1$, $\mathbf{1}^\top z=t$, z≥0, t≥0 and $l_j$ t≤$a_j^\top z$≤$u_j$ t, then minimize or maximize $b^\top z$. The experiments use three classes. Eliminating the healthy-class weight leaves a two-dimensional simplex, which is intersected with confidence half-planes. A positive-denominator linear-fractional function attains an extremum at a polygon vertex. Thus no mixture grid is used to estimate the bounds.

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

The program samples aggregate binomial counts by mode-centered probability recurrences and inverse-CDF sampling in JavaScript binary64. It does not generate individual event trajectories. A deterministic pseudorandom seed rule makes all 315,000 policy evaluations reproducible. They are not 315,000 independent configurations. Three additional reset-misspecification configurations contain 1,000 replications each. Nine structural checks cover probability calibration, analytic extrema, feasible-set behavior, a sampler mean and a simplex-grid cross-check. The latter is a diagnostic check, not a numerical proof of general correctness.

# 5. Results

At $\pi$=0.20, exact knowledge of the continuous-screen pass probability 0.90 identifies the risk interval [1/12,5/48], or [8.3333%,10.4167%]. The 9.375% threshold lies inside it. Thus even unlimited observations from this unchanged screen do not determine the decision. Repeating the same screen produced no resolved decisions at n=100,000 in the five mixture settings shown in Table 1.

Table 1 reports the proportion of all runs producing either support or rejection; unresolved and incompatible outcomes do not count as resolved decisions. Each entry uses 1,000 replications and a maximum planned-time budget of 12,000,000 units. At $\theta$=0.5, true risk equals the threshold and non-resolution is expected from the conservative decision rule.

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

# 6. An omitted reset mechanism

The stress population contains 80% H and 20% W items whose age is retained across resets, while inference still assumes full resetting. This retained-age convention is an explicit model choice inspired by virtual-age descriptions [5], not an experimentally established property of any controller. Target-screen survivors enter the mission at age 60; W's mission-failure probability is 1−2⁻⁸. The true accepted-population risk is 11.067708%, above the 9.375% threshold.

For the twelve-session audit, the E, full-reset W and age-retaining W pass probabilities are 0.5677522, 0.9622084 and 0.6298392, respectively. The stress population's audit pass probability is 0.92596785, and its continuous-screen pass probability remains 0.90. A different, strictly positive population within the assumed catalog reproduces both values exactly. Its fault-capable fraction is 0.20 and its within-fault Weibull fraction is 0.15739905, giving a fitted mission risk of only 8.661248%.

The two populations have identical binomial observation laws under these two tests but opposite threshold decisions. No increase in these two sample sizes can distinguish them. In the stress simulation, coverage fell from 100% at n=1,000 to 24.2% at n=10,000 and 0% at n=100,000. At the last setting, 661/1,000 runs falsely supported the unsafe population, and none produced an incompatibility warning. This does not contradict the in-catalog theorem: its premise was deliberately violated. It demonstrates why a nonempty confidence set and a narrower interval do not validate the reset mechanism.

# 7. Discussion and conclusion

Three limitations govern interpretation. First, the component catalog and its hazard laws are specified rather than learned. Finite-mixture sharpness is conditional on that catalog and does not imply robustness to a continuous family of unknown mechanisms. Adding age-retaining classes would restore their eligibility but could widen the bounds or require additional observation types; more data from the same two tests would still not automatically settle the decision. Second, the benchmark intentionally aligns continuous-screen pass rates. It establishes a possibility and an inferential mechanism, not how frequently this problem occurs in industrial populations. Third, the audit library, one-unit reset cost, healthy reference and 120-unit mission are illustrative. Dependent lots, unobserved environments, imperfect detection and measurement error are not covered by the stated guarantee.

The evidence supports a limited conclusion. Pass-rate precision, mission-risk identification and model validity are distinct requirements. Under a specified catalog, optimized confidence-set bounds provide a transparent support/reject/unresolved decision. A diagnostic audit can remove some structural ambiguity, but its value must be compared with strong fixed schedules and direct mission observation at a declared cost. This study finds no adaptive-resolution advantage over fixed12 and documents a precise reset-model failure that additional repetitions cannot cure. It supports reporting unresolved decisions and explicit catalog assumptions, not certifying the reliability of physical controllers. No hardware data are required to establish these mathematical counterexamples; hardware claims would require separate evidence.

# Appendix A. Proofs and exact checks

## A1. Vertex endpoint property

Any point of a nonempty compact polytope is a convex combination of its vertices $v_i$, with weights $\lambda_i$. When $s^\top v_i$>0, R(Σ$\lambda_i$ $v_i$) is the weighted average of R($v_i$), using normalized weights $\lambda_i$ $s^\top v_i$. Its value lies between the smallest and largest vertex risks. Therefore polygon-vertex evaluation gives the sharp endpoints for the three-class feasible set, up to floating-point arithmetic.

## A2. Fiber identification criterion

Let d=b−$R_0$s. Since R($w_0$)=$R_0$, $d^\top w_0$=0. If d belongs to the row space of M, every compatible w satisfies dᵀ(w−$w_0$)=0, so $d^\top w$=0 and R(w)=$R_0$. Conversely, if d is outside the row space, some v in null(M) has $d^\top v$≠0. Strict positivity of $w_0$ permits $w_0$±tv for sufficiently small positive t. Both mixtures are feasible, preserve the observations and normalization, but their risk differences from $R_0$ have opposite signs because the denominators remain positive. Hence risk is not identified. The proof requires an interior mixture or its correctly restricted feasible face.

## A3. Two-stage error control

Let $E_1$ denote coverage of the first batch's pass probability and $E_2$ coverage of the second batch's selected-audit probability. Hoeffding's inequality gives P($E_1$ᶜ)≤$\alpha$/2. Fresh sampling after audit selection gives P($E_2$ᶜ | D₁)≤$\alpha$/2 for every first-stage history under the stated model. Averaging over D₁ and taking a union bound gives P($E_1$∩$E_2$)≥1−$\alpha$. If the catalog is correct, the true mixture then belongs to the feasible set, so L≤R≤U. A support verdict with R>$\varepsilon$ implies a coverage failure and has probability at most $\alpha$. This is control for the declared two-stage procedure, not an anytime-valid sequence.

## A4. Exact baseline range

For a continuous-screen pass probability of 0.90, $w_E$+$w_W$=0.20. The numerator 0.375$w_E$+0.46875$w_W$ ranges from 0.075 to 0.09375, while the denominator is 0.90. Thus the endpoints are 1/12 and 5/48. No number of repetitions of that identical binary screen changes this exact range.

## A5. Cross-catalog observational alias

Define the three audit survival probabilities by

$$
\begin{aligned}
A&=\exp[-\log(2)\,49/60],\\
B&=\exp[-\log(2)\,49^2/(3600\cdot12)],\\
C&=\exp[-\log(2)\,49^2/3600].
\end{aligned}
$$

The observed stress audit probability is $0.8+0.2C$. Set $\theta^\star=(C-A)/(B-A)$. A full-reset population with weights $0.8$, $0.2(1-\theta^\star)$ and $0.2\theta^\star$ produces the same audit probability. Both populations also have continuous-screen pass probability $0.90$. Their two independent binomial count laws therefore coincide for every pair of sample sizes. Their mission risks differ as calculated in Section 6, proving that those observations alone cannot validate the extrapolation.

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
ChatGPT assisted with literature retrieval, mathematical exposition, code development, numerical execution in a JavaScript tool runtime, and manuscript drafting. The code was subsequently executed and checked against the reference summaries on GitHub Actions. Responsibility for the final manuscript and its scientific claims rests with the human author.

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