# Reading the additional road comparisons

The 2019–2023 outcomes had been inspected before the new comparisons.
Use these years for exploration. Fit to the original 348 training roads from
2023. Preserve the full-sharing prediction F and its crash margin. Vary the
distribution of extra casualties per crash and the way its mean is fitted.
The alternatives in severity.py are conditional likelihood fits. They are
distinct from the earlier joint Bayesian model. In diagnostics.py the
conditional checks hold the reported C fixed and evaluate the structural
model. Identifier groups probe sensitivity to influential groups of roads.

## Additional historical comparison, fixed before calculating the 2018 scores

The archive already contains 2018. It is the next year before the panels used
above. Year and road ID coverage (149 matches) were checked for this comparison.
Use all matches to the 2023 test IDs, including any inconsistent counts. Use
2018 covariates and the same training centering, with no updates on 2018.
This is a retrospective check on recurring roads and is not independent
geographical or prospective validation.

Freeze the six training fits in severity_fits.json. Keep the exact Beta(1,99)
weight calculated separately for each mixture. Compare mean log probability
of the published pair for the pooled Poisson mixture against full sharing,
pooled geometric against pooled Poisson, pooled fitted-shape NB against
pooled geometric, and class-specific NB against pooled NB. Report all four
contrasts with paired road-level standard errors. Do not select a new fit
or change the comparison based on these results.

Count observed roads with C > 0, V > 0 and either positive. Compare with
the expectations from F and the strict per-crash rule. Check the published
indices. Conditional on positive C, count rows with V = C and compare the
fixed Poisson, geometric and pooled fitted-shape NB models with exact central
95% intervals. Also calculate the number with V - C >= 4 and the maximum
extra count. Report incompatible records independently of the summaries.
Run severity.py and diagnostics.py before extension_2018.py.
