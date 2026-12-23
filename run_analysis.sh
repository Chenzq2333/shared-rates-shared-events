#!/usr/bin/env bash
# Use a disposable working copy for computations that regenerate archived outputs.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
mkdir -p figures results empirical_dec/{results,figures,exposure/results,exposure/figures}
run() { printf '\nRunning %s\n' "$*"; python3 -B "$@"; }
figures() {
  run analysis/revisions.py
  run analysis/road_figures.py
  run analysis/sharing_structure.py
  run analysis/method_audit/plot_scores.py
  run analysis/forecast_figure.py
}
roads() {
  run empirical_dec/empirical_analysis.py --cv --force
  run empirical_dec/exposure/exposure_analysis.py --cv --force
  run empirical_dec/report_empirical.py
  run empirical_dec/exposure/report_exposure.py
  run empirical_dec/score_decomposition/evaluate.py
  run empirical_dec/poisson_baseline/poisson_baseline.py
  run empirical_dec/recording_rule/evaluate.py
  run empirical_dec/score_decomposition/support_bound.py
  run empirical_dec/robust_recording/evaluate_mixture.py
  run empirical_dec/mark_sensitivity/evaluate.py
  run empirical_dec/mark_sensitivity/check_equal_counts.py
  run empirical_dec/score_decomposition/double_zero_check.py
  run empirical_dec/transfer_2019/evaluate.py
  run empirical_dec/revision_checks/severity.py
  run empirical_dec/revision_checks/diagnostics.py
  run empirical_dec/revision_checks/extension_2018.py
  run analysis/road_comparisons.py
  run empirical_dec/risk_checks/severity_link.py
  run empirical_dec/risk_checks/uncertainty.py
}
rolling() {
  for item in forward bridge joint_forward forecast_checks single_crash persistence prefix_pool; do
    run "empirical_dec/risk_checks/$item.py"
  done
}
simulations() {
  run analysis/method_audit/projection.py
  run analysis/fitting_study.py
  run analysis/locked_margins.py --workers 2
  run analysis/joint_zero_study.py
  run analysis/method_audit/simulation_scores.py
  run analysis/method_audit/paired_targets.py
  run analysis/bootstrap_revision.py --workers 2
}
case "${1:-figures}" in
  figures) figures ;;
  check) run empirical_dec/empirical_analysis.py --validate-only
         run empirical_dec/nb_joint/validate.py
         run analysis/bootstrap_revision.py --smoke --workers 2 ;;
  roads) roads ;;
  rolling) rolling ;;
  all) roads; rolling; simulations; figures ;;
  *) echo "Usage: bash run_analysis.sh [figures|check|roads|rolling|all]" >&2; exit 2 ;;
esac
