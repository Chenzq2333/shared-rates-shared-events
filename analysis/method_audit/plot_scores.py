"""Plot two partitions of the held-out log score on the same test pairs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEAL, RUST, INK = "#08676B", "#A64C30", "#213E54"


def panel_inputs():
    sim = pd.read_csv(HERE / "simulation_summary.csv").set_index(["scenario", "n"]).loc[("partial_gamma", 1600)]
    road = pd.read_csv(ROOT / "empirical_dec/score_decomposition/contrasts.csv")
    road = road[(road.pair == "overlapping_victims") & (road.right == "anchored_zero")].set_index("left")
    event = pd.read_csv(HERE / "target_comparisons.csv")
    event = event[(event.left == "sharing") & (event.right == "refit")].set_index(["group", "train_n"])
    panels = []
    for name, fit, title in [
            (("partial_gamma", 1600), sim, "Simulated pairs"),
            (("overlapping_victims", 348), road, "Casualty crashes and casualties")]:
        if name[0] == "partial_gamma":
            shared = ([0, fit.sharing, fit.sharing], [0, fit.sharing_mcse, fit.sharing_mcse])
            refit = (fit[["marginal", "pairing", "joint"]], fit[["marginal_mcse", "pairing_mcse", "joint_mcse"]])
        else:
            def contributions(model):
                row = fit.loc[model]
                return (row[["marginal_sum_gain", "pairing_gain", "joint_gain"]],
                        row[["marginal_sum_se", "pairing_se", "joint_se"]])

            shared = contributions("anchored_selected")
            refit = contributions("jointly_fitted_zero")
        row = event.loc[name]
        targets = (row[["double_zero", "remaining", "joint"]], row[["double_zero_se", "remaining_se", "joint_se"]])
        np.testing.assert_allclose(np.asarray(shared[0])[-1] - np.asarray(refit[0])[-1], row.joint, atol=1e-12)
        panels.append((title, shared, refit, targets))
    return panels


def plot_rows(ax, estimates, offset, color, marker):
    mean, se = (np.asarray(part, float) for part in estimates)
    ax.errorbar(mean, np.array([2, 1, 0]) + offset, xerr=1.96 * se, fmt=marker,
                color=color, markersize=5.5, capsize=3, elinewidth=1.4)


def main():
    with plt.rc_context({"font.size": 9.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey="row")
        fig.subplots_adjust(left=.250, right=.98, top=.83, bottom=.109, wspace=.23, hspace=.92)
        fig.text(.012, .959, "A    What changes relative to the anchored null?",
                 weight="bold", color=INK, fontsize=11)
        fig.text(.012, .465, "B    What does fitted sharing gain over the refitted null?",
                 weight="bold", color=INK, fontsize=11)
        fig.legend(handles=[Line2D([], [], color=color, marker=marker, linestyle="none", label=label)
                            for color, marker, label in [(TEAL, "o", "Fitted sharing"),
                                                         (RUST, "s", "Refitted null")]],
                   bbox_to_anchor=(.5, .947), loc="upper center", frameon=False, ncol=2, fontsize=9)
        for col, (title, shared, refit, targets) in enumerate(panel_inputs()):
            upper, lower = axes[:, col]
            for ax in (upper, lower):
                ax.axvline(0, color="#93A5A9", lw=1, zorder=0)
                ax.axhspan(-.44, .44, color="#F0F5F6", zorder=-2)
                ax.set_ylim(-.50, 2.50)
                ax.tick_params(axis="y", length=0)
                ax.spines[["left", "right", "top"]].set_visible(False)
                ax.set_title(title, loc="left", fontsize=9.6, weight="bold")
            upper.set_yticks([2, 1, 0], ["Marginal sum", "Pairing term", "Joint gain"])
            lower.set_yticks([2, 1, 0], ["Double-zero indicator", "Conditional term¹", "Joint gain"])
            plot_rows(upper, shared, .135, TEAL, "o")
            plot_rows(upper, refit, -.135, RUST, "s")
            plot_rows(lower, targets, 0, INK, "o")
            if col == 0:
                upper.set_xticks([-.004, 0, .004, .008, .012], ["−.004", "0", ".004", ".008", ".012"])
                lower.set_xticks([0, .002, .004, .006, .008], ["0", ".002", ".004", ".006", ".008"])
                lower.set_xlabel("nats per test pair")
            else:
                upper.set_xticks([-.2, -.1, 0, .1, .2], ["−.2", "−.1", "0", ".1", ".2"])
                lower.set_xticks([0, .1, .2], ["0", ".1", ".2"])
                lower.set_xlabel("nats per test road")
        fig.text(.012, .012, "¹ The conditional term is zero for a double zero. Both terms are averaged over all test pairs.", fontsize=8.4)
        fig.savefig(HERE / "heldout_score_changes.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
