# Road-level empirical extension

Design frozen on 2026-12-03 before fitting or scoring. The dataset was inspected only for field meanings, coverage, duplicate identifiers, missingness, and count/rate consistency before this document was written.

## Population and source

Use all 498 unique roads in the latest complete year, 2023, from the Junta de Castilla y León public `Accidentalidad por carreteras` CSV. The raw snapshot contains 3,962 rows for 2016–2023. The primary pair is ASV (accidents without victims) and ACV (accidents with victims). Verify ACV from the official IP identity, and ASV+ACV from the IAT identity, using reported road length and average daily traffic. Counts of victims are MUERTOS+HERIDOS. The 2016 ASV/ACV labels show an apparent reversal relative to the IP identity and casualty constraints; this study uses 2023 without altering source labels.

## Primary fixed split and fitting

Order road IDs by SHA256 of `20261203|2023|NOMBRE`, with the first 348 roads in training and the remaining 150 held out. Save all IDs before fitting. Use the same split for every comparison.

Fit common Gamma–Poisson convolution margins on training data only. Analyze (1) an intercept-only model and (2) a prespecified covariate model with separate log residual intensities for each count: intercept, log road length, log average daily traffic, and indicators for CP and CL road classes (B reference). Center the two log covariates using training data only. Keep baseline b and Gamma shape alpha common to both coordinates and all roads. Include b=0 and the Poisson closure as explicit fitting candidates. Freeze every fitted marginal parameter, then fit the single sharing rate eta in [0,b] from the training joint likelihood. Compare eta=0, fitted eta, and eta=b on the identical held-out roads. Score joint log probability and Brier loss for the event (0,0); no selection uses held-out scores. Report road-level paired score standard errors and, as a sensitivity to geographic clustering, uncertainty resampled by province prefix. Interpret these as predictive summaries for this split, not repeated-training Monte Carlo errors.

## Diagnostic and supporting analyses

Fit the intercept-only Gamma M0 joint likelihood on the training roads and calibrate the sample-only positive-part covariance contrast with 1,999 fitted-null bootstrap samples. The raw statistic is defined on every count sample. This check assumes exchangeable roads under the fitted model; exposure heterogeneity and spatial dependence limit its inferential interpretation. If a covariate Gamma M0 fit is available, also simulate conditional on the fixed training covariates, using the same sample-only statistic; label this a model-based conditional diagnostic.

For the overlapping secondary pair ACV and MUERTOS+HERIDOS, repeat the fixed-split common-margin prediction comparison and report the support restriction: each casualty-producing accident contributes at least one victim, so casualties>=ACV and both variables share zeros. A fitted shared component here describes overlapping outcomes and cannot establish a common-shock accident mechanism. This supporting pair is not substituted for the primary pair based on predictive performance.

Numerical checks compare conditional joint probabilities against the existing exact enumeration implementation on manageable rows, verify probability normalization and identical margins on an extended grid, check analytic gradients by finite differences, and audit eta with a dense scalar grid. Preserve raw observations, all fit starts and warnings, row-level held-out probabilities/scores, source hashes, and source documentation. Runtime permitting, five-fold cross-validation repeats the same fitting procedure with folds assigned by the initial outcome-independent hash order modulo five; it is a separately labeled sensitivity analysis.
