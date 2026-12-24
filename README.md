# Shared Rates, Shared Events

In 2023, one crash on SO-920 injured six people. On P-405, six crashes each injured one person. We predict how many crashes involve casualties and how many people are injured or killed on each road in Castilla y León, Spain.

## Reproduce the seven figures

Run from the repository root with Bash and Python 3.9–3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash run_analysis.sh figures
```

The script uses the supplied estimates and writes PDFs to `figures/`, except for Figure 4 in `analysis/method_audit/heldout_score_changes.pdf`.

## Check the estimates

```bash
python3 -B checks/check_pairing.py
python3 -B checks/check_baseline.py
python3 -B checks/check_prior.py
python3 -B checks/check_posterior.py
python3 -B checks/check_severity.py
```

## Refit the models

Use a fresh checkout and a C++11 compiler (`c++` or `CXX`). Refitting replaces some of the supplied estimates. The 2023 analysis fits 348 roads and checks predictions on 150 others. The rolling analysis makes 2,477 one-year-ahead forecasts for 2019–2023.

```bash
bash run_analysis.sh roads
bash run_analysis.sh rolling
python3 -B checks/check_forecasts.py --roads .
python3 -B checks/check_hurdle.py
```

The single-crash and hurdle fits in Figure 7 are exploratory. Both estimate severity from earlier years.

- `bash run_analysis.sh check` checks the split and probability calculations and runs a small bootstrap experiment.
- `bash run_analysis.sh all` refits the models, runs the [simulations](analysis/SIMULATIONS.md), and redraws the figures.
- After `roads`, `python3 -B checks/check_posterior.py --long` runs the four longer chains in Appendices C and H. It leaves the supplied draws intact.

The 2019 comparison requires the supplied posterior draws. To resample, run `python3 empirical_dec/nb_joint/fit.py` after `roads` in a separate checkout.

## Data

Junta de Castilla y León, Dirección General de Carreteras e Infraestructuras. [Accidentalidad por carreteras](https://datos.gob.es/es/catalogo/a07002862-accidentalidad-por-carreteras1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [regional CSV](https://datosabiertos.jcyl.es/web/jcyl/risp/es/transporte/accidentalidad-carreteras/1284967604431.csv) was retrieved on 3 December 2026 and is included unchanged. Derived tables add casualty totals, split and fold assignments, predictions, and scores. The rolling analysis excludes the 2019 total row. The license covers the regional data only.

Two optional checks download public records from Spain’s Dirección General de Tráfico.

```bash
python3 empirical_dec/source_audit/check_sg222.py --download
python3 empirical_dec/source_audit/check_so920.py --download
```
