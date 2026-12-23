# Shared Rates, Shared Events

How many crashes on a road will involve casualties, and how many people will be injured or killed? This project compares shared road risk with shared events at fixed margins, then models casualties per crash. For one-year-ahead forecasts, the model uses earlier crashes to update risk on each road.

The 2023 comparison uses 348 training roads and 150 held-out roads in Castilla y León, Spain. A separate retrospective analysis makes 2,477 rolling forecasts for 2019–2023. Each forecast uses road characteristics and crash records through the previous year. The report is submitted separately.

## Run locally

Use Bash and Python 3.9–3.12. The original numerical environment used Python 3.9.6. The C++ checks and historical posterior comparison require a C++11 compiler available as `c++` or via `CXX`. No TeX installation is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash run_analysis.sh figures
```

The default command uses saved inputs and redraws all six figures without fitting models. The script writes Figures 1, 2, 3, 5 and 6 to `figures/` and Figure 4 to `analysis/method_audit/heldout_score_changes.pdf`. The plotting inputs contain only the design and marginal coefficients needed from the constant-baseline fit. Refit the roads before using that fit for other analyses.

Use a fresh working copy for the commands below. They write new results and can replace the supplied figure inputs. The offline commands use the archived regional data.

| Command | What it does |
| --- | --- |
| `bash run_analysis.sh check` | Recreate the split, check the native probability kernel and run a small bootstrap test. |
| `bash run_analysis.sh roads` | Refit the 2023 models and five folds, check joint scores and the counting rule, then score historical panels and examine parameter uncertainty. |
| `bash run_analysis.sh rolling` | Refit the rolling models, score the forecasts and assess sensitivity to grouping and risk persistence. |
| `bash run_analysis.sh all` | Run both road workflows, the population KL calculation, the full simulation and bootstrap experiments, then redraw all figures. This is computationally intensive. |

The key outputs are `empirical_dec/score_decomposition/contrasts.csv`, `empirical_dec/poisson_baseline/annual.csv`, `empirical_dec/risk_checks/joint_summary.json` and `empirical_dec/risk_checks/forecast_checks.json`. Simulation settings are in `analysis/SIMULATIONS.md`. The bootstrap imports only the diagnostic functions from `analysis/power_study.py`.

## Frozen posterior and optional checks

The 2019 comparison and the uncertainty analysis use the recorded posterior in `empirical_dec/nb_joint/draws.npz` and the corresponding sampler settings. The 2019 evaluator checks the exact byte digests of the posterior archive and model specification. The offline commands keep both intact.

To examine chain diagnostics after the road workflow, run `python3 empirical_dec/nb_joint/evaluate.py`. To draw a new sample, run `python3 empirical_dec/nb_joint/fit.py` in a **separate copy** after fitting the roads. That command overwrites the draws and sampler settings. A new archive may differ at the byte level and cannot substitute for the pinned input.

The two optional checks below read public workbooks from Spain’s Dirección General de Tráfico and verify their checksums. They require internet access. No national crash workbook is included.

```bash
python3 empirical_dec/source_audit/check_sg222.py --download
python3 empirical_dec/source_audit/check_so920.py --download
```

## Data attribution

Junta de Castilla y León, Dirección General de Carreteras e Infraestructuras. [Accidentalidad por carreteras](https://datos.gob.es/es/catalogo/a07002862-accidentalidad-por-carreteras1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [regional CSV](https://datosabiertos.jcyl.es/web/jcyl/risp/es/transporte/accidentalidad-carreteras/1284967604431.csv) is an unchanged snapshot retrieved on 3 December 2026. The spelling of `empirical_dec/raw/accidentalidad_carretaras.csv` is intentional. Its SHA-256 is `859ea0f1d72565809bab0383011c6ad9720cf15a8b33fe46544e0f2bd3094ad4`.

Derived tables add casualty totals, split and fold assignments, fitted probabilities and score comparisons. The rolling analysis uses 2018–2023 and omits the 2019 total row. The data license applies to the regional data. No separate software license is granted here.
