"""Draw a fixed-marginal shared-event example from exact count probabilities.

The graphical models integrate out private counts. Conditional on tau and R,
X_j - R is Poisson(b - eta + lambda_j * tau), independently over coordinates.
The heatmaps show individual probabilities, without renormalizing the crop.
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
from scipy.stats import gamma, nbinom, poisson
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from count_models import Kernel


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
BLUE, ORANGE, INK = "#28638C", "#B85420", "#24313D"
B, LAM, ALPHA, ETA = 1.0, np.array([1.0, 2.0]), 2.0, 0.4


def marginal(eta, lam, cutoff=12):
    counts = np.arange(cutoff + 1)
    baseline = np.convolve(poisson.pmf(counts, eta),
                           poisson.pmf(counts, B - eta))[:cutoff + 1]
    residual = nbinom.pmf(counts, ALPHA, ALPHA / (ALPHA + lam))
    return np.convolve(baseline, residual)[:cutoff + 1]


def independent_probability(x, eta):
    """Quadrature of the conditional bivariate Poisson, separate from Kernel."""
    def integrand(tau):
        terms = [poisson.pmf(r, eta)
                 * poisson.pmf(x[0] - r, B - eta + LAM[0] * tau)
                 * poisson.pmf(x[1] - r, B - eta + LAM[1] * tau)
                 for r in range(min(x) + 1)]
        return sum(terms) * gamma.pdf(tau, ALPHA, scale=1.0 / ALPHA)
    return quad(integrand, 0, np.inf, epsabs=2e-13, epsrel=2e-11)[0]


def arrow(ax, p, q, color=INK):
    p, q = np.array(p), np.array(q)
    delta = (q - p) / np.linalg.norm(q - p)
    ax.add_patch(FancyArrowPatch(p + 0.082 * delta, q - 0.087 * delta,
                                arrowstyle="-|>", mutation_scale=11,
                                linewidth=1.15, color=color, zorder=1))


def node(ax, at, text, observed=False, color=INK):
    ax.add_patch(Circle(at, .080, facecolor="#DFE5E8" if observed else "white",
                        edgecolor=color, linewidth=1.2, zorder=2))
    ax.text(*at, text, ha="center", va="center", fontsize=12, color=color, zorder=3)


def dag(ax, shared):
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.axis("off")
    counts = ((.24, .36), (.76, .36))
    tau = (.28, .79) if shared else (.50, .79)
    for p in counts:
        arrow(ax, tau, p, BLUE)
    if shared:
        r = (.72, .79)
        for p in counts:
            arrow(ax, r, p, ORANGE)
        node(ax, r, "$R$", color=ORANGE)
    node(ax, tau, r"$\tau$", color=BLUE)
    ax.text(.5, .95,
            r"$R\sim\mathrm{Pois}(\eta)$, independent of $\tau$" if shared
            else r"$\tau\sim\mathrm{Gamma}(\alpha,\alpha)$",
            ha="center", fontsize=9)
    for j, p in enumerate(counts):
        node(ax, p, f"$X_{j + 1}$", observed=True)
    eq = (r"$X_j-R\mid\tau,R\sim\mathrm{Pois}(b-\eta+\lambda_j\tau)$" if shared
          else r"$X_j\mid\tau\sim\mathrm{Pois}(b+\lambda_j\tau)$")
    ax.text(.5, .12, eq, ha="center", va="center", fontsize=9)
    ax.text(.5, .015, "Conditional laws are independent over $j$", ha="center", fontsize=9,
            color="#485660")


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.fontsize": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .7, "savefig.dpi": 180})
    grid = np.array([(x, y) for y in range(9) for x in range(9)])
    kernel = Kernel(grid, "P")
    joint = [np.exp(kernel.evaluate([B - e, e, *LAM], ALPHA)).reshape(9, 9)
             for e in (0.0, ETA)]
    marginal_error = max(np.max(np.abs(marginal(0, l) - marginal(ETA, l))) for l in LAM)
    zero_formula = [np.exp(-2 * B + e) * (ALPHA / (ALPHA + LAM.sum())) ** ALPHA
                    for e in (0.0, ETA)]
    zero_error = max(abs(p[0, 0] - q) for p, q in zip(joint, zero_formula))
    quadrature_error = max(abs(joint[k][x[1], x[0]] - independent_probability(x, e))
                           for k, e in enumerate((0.0, ETA))
                           for x in ((0, 0), (1, 2), (4, 3), (7, 8)))
    assert marginal_error < 1e-14
    assert zero_error < 1e-14
    assert quadrature_error < 2e-11
    assert abs(zero_formula[1] / zero_formula[0] - np.exp(ETA)) < 1e-14

    fig = plt.figure(figsize=(6.3, 7.65))
    gs = fig.add_gridspec(3, 2, left=.095, right=.89, bottom=.14, top=.95,
                          height_ratios=(1.16, .84, 1.12), wspace=.34, hspace=.49)
    for j, shared in enumerate((False, True)):
        ax = fig.add_subplot(gs[0, j])
        dag(ax, shared)
        ax.set_title((r"(a) $M_0$ shares a factor" if not shared
                      else r"(b) $M_{0.4}$ also shares a count"), loc="center", pad=8)
    x = np.arange(13)
    for j in range(2):
        ax = fig.add_subplot(gs[1, j])
        ax.plot(x, marginal(0, LAM[j]), color=BLUE, lw=1.7, marker="o", ms=3.5,
                label=r"$M_0$", zorder=2)
        ax.plot(x, marginal(ETA, LAM[j]), color=ORANGE, lw=1.5, ls=(0, (4, 2)),
                marker="o", mfc="white", mec=ORANGE, ms=3.5, label=r"$M_{0.4}$", zorder=3)
        ax.set_title(f"({chr(99 + j)}) Marginal of $X_{j + 1}$", pad=8)
        ax.set(xlim=(-.3, 12.3), ylim=(0, .31), xlabel=f"Count $x_{j + 1}$")
        ax.set_xticks((0, 3, 6, 9, 12)); ax.set_yticks((0, .1, .2, .3))
        if j == 0:
            ax.set_ylabel("Probability")
        ax.grid(axis="y", color="#D8DFE3", lw=.5)
        ax.legend(frameon=False, loc="upper right", handlelength=2.4)

    vmax = max(p.max() for p in joint)
    axes = []
    for j, prob in enumerate(joint):
        ax = fig.add_subplot(gs[2, j]); axes.append(ax)
        im = ax.imshow(prob, origin="lower", extent=(-.5, 8.5, -.5, 8.5),
                       cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        ax.add_patch(Rectangle((-.5, -.5), 1, 1, fill=False, ec=ORANGE, lw=1.45))
        ax.set(xlabel=r"Count $x_1$", ylabel=r"Count $x_2$")
        ax.set_xticks((0, 2, 4, 6, 8)); ax.set_yticks((0, 2, 4, 6, 8))
        ax.set_title((r"(e) Joint mass at $\eta=0$" if j == 0
                      else r"(f) Joint mass at $\eta=0.4$"), pad=8)
        ax.text(.5, -.33, f"$P(X_1=X_2=0)={zero_formula[j]:.5f}$",
                transform=ax.transAxes, ha="center", fontsize=9.4, color=ORANGE)
    box = axes[-1].get_position()
    cax = fig.add_axes([.913, box.y0, .016, box.height])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    cb.ax.set_title("Prob.", size=8, pad=7)
    fig.text(.5, .018,
             r"$b=1,\ (\lambda_1,\lambda_2)=(1,2),\ \tau\sim\mathrm{Gamma}(2,2)$. Shaded nodes are observed.",
             ha="center", fontsize=9, color="#485660")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"sharing_structure.{ext}")
    plt.close(fig)
    print(json.dumps({"marginal_max_abs_error": float(marginal_error),
                      "p00_formula_max_abs_error": float(zero_error),
                      "quadrature_max_abs_error": float(quadrature_error),
                      "p00": zero_formula, "heatmap_common_vmax": float(vmax),
                      "heatmap_displayed_probability_mass": [float(p.sum()) for p in joint],
                      "figure_pdf": str(OUT / "sharing_structure.pdf")}, indent=2))


if __name__ == "__main__":
    main()
