"""Draw the joint forecast and the single-crash check in Figure 7."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from check_severity import check


def draw(root):
    scores = check(root)
    data = scores.groupby('year')[['pooled', 'single', 'hurdle', 'observed']].sum()
    navy, teal, ink, rule, clay = '#183A58', '#006D70', '#1D2D37', '#B6CCD2', '#B34A2E'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    W, H = 468, 466
    f = plt.figure(figsize=(W / 72, H / 72))
    ax = f.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()
    labels = []

    def put(x, y, s, size=9.5, col=ink, b=False, ha='left', end=468):
        lab = ax.text(x, y, s, ha=ha, va='center', fontsize=size, color=col, weight='bold' if b else 'normal')
        labels.append((lab, end))

    def line(x1, x2, y1, y2, color=rule, lw=.7, ls='-'):
        ax.plot([x1, x2], [y1, y2], lw=lw, c=color, ls=ls, solid_capstyle='butt')

    def strip(y):
        line(0, W, y, y, navy, 1)

    def down(x, y0, y1):
        style = dict(arrowstyle='-|>', lw=.85, color=navy, shrinkA=0, shrinkB=0, mutation_scale=9)
        ax.annotate('', xy=(x, y1), xytext=(x, y0), arrowprops=style)

    put(0, 9, "A    How the final model predicts one road next year", 11.4, navy, True)
    strip(22)
    put(234, 37, "Use all earlier records to fit the rates, severity, and fallback weight.", 9.65, ink, False, 'center')
    put(234, 53, r"Draw this road’s risk $\tau$ from its posterior given earlier crash counts.", 9.65, ink, False, 'center')
    down(234, 65, 78)
    ax.add_patch(Rectangle((28, 80), 412, 37, fc='#EDF3F7', ec='none'))
    put(234, 90, "Draw the number of casualty crashes", 10, navy, True, 'center')
    put(234, 107, r"$C\mid\tau\ \sim\ \mathrm{Poisson}(b_t+\lambda_t\tau)$", 11, navy, False, 'center')
    line(234, 234, 117, 127, navy, .85)
    line(113, 355, 127, 127, navy, .85)
    for x in [113, 355]:
        down(x, 127, 138)
    ax.add_patch(Rectangle((0, 141), 226, 74, fc='#E7F4F2', ec='none'))
    ax.add_patch(Rectangle((242, 141), 226, 74, fc='#EDF3F7', ec='none'))
    put(113, 154, r"Per-crash law, probability $1-\bar{\varepsilon}$", 10, teal, True, 'center', 224)
    put(355, 154, r"Fallback, probability $\bar{\varepsilon}$", 10, navy, True, 'center')
    put(113, 174, r"Each of the $c$ crashes adds one", 9.5, ink, False, 'center', 224)
    put(113, 188, r"casualty plus geometric extras", 9.5, ink, False, 'center', 224)
    put(113, 202, r"of mean $\theta$. If $c=0$, set $V=0$.", 9.5, ink, False, 'center', 224)
    put(355, 174, r"Draw $V$ from $F(v\mid c)$, conditional", 9.5, ink, False, 'center')
    put(355, 188, r"on the same $c$. This law integrates", 9.5, ink, False, 'center')
    put(355, 202, "over a fresh road factor.", 9.5, ink, False, 'center')
    formula = r"$\Pr(V\geq 2\mid C=1)=(1-\bar{\varepsilon})\,\theta/(1+\theta)+\bar{\varepsilon}\,F(V\geq2\mid C=1)$"
    put(234, 235, formula, 11.4, navy, False, 'center')
    put(0, 265, "B    How often did a single casualty crash harm several people?", 10.35, navy, True)
    strip(279)
    violet = '#725497'

    def mark(x, y, k):
        if k == 'actual':
            line(x, x, y - 6, y + 6, clay, 2.)
        elif k == 'pooled':
            ax.plot(x, y, marker='o', mec=navy, mfc='white', ms=5.2, mew=1.1)
        elif k == 'single':
            ax.plot(x, y, marker='D', mec=teal, mfc=teal, ms=4.6, mew=0.9)
        else:
            ax.plot(x, y, marker='^', mec=violet, mfc=violet, ms=5.4, mew=0.8)

    def scale(v):
        return 44 + (v - 20) * 10.1

    put(0, 295, "Year", 9.1, navy, True)
    styles = [('pooled', 235, navy, 'Pooled'), ('single', 297, teal, 'Single'),
              ('hurdle', 354, violet, 'Hurdle'), ('actual', 415, clay, 'Observed')]
    for k, x, col, label in styles:
        mark(x - 7, 295, k)
        put(x, 295, label, 8.85, col, True)
    for v in (20, 24, 28, 32, 36):
        x = scale(v)
        put(x, 295, str(v), 8.6, navy, False, 'center')
        line(x, x, 305, 423, '#D3DFE5', .7)

    def values(y, vs, b=False):
        for x, v, (_, _, col, _) in zip([268, 323, 384, 454], vs, styles):
            put(x, y, str(int(v)) if col == clay else f'{v:.2f}', 9.7 if b else 9.4, col, b, 'right')

    for i, (year, row) in enumerate(data.iterrows()):
        y = 317 + i * 23.6
        put(0, y, str(year), 9.4, navy, True)
        line(scale(row.hurdle), scale(row.pooled), y, y, '#A1B7C3', 1.1)
        for v, (k, _, _, _) in zip(row.tolist(), styles):
            mark(scale(v), y, k)
        values(y, row.tolist())
    line(0, W, 426, 426)
    put(0, 442, "All five years", 9.8, navy, True)
    values(442, data.sum(), True)
    strip(457)
    f.canvas.draw()
    for t, end in labels:
        box = t.get_window_extent().transformed(ax.transData.inverted())
        assert box.x0 >= -.1 and box.x1 <= end, (t.get_text(), box)
    (root / "figures").mkdir(exist_ok=True)
    f.savefig(root / "figures" / "final_forecast.pdf", metadata={"CreationDate": None})
    plt.close(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root")
    draw(parser.parse_args().project.resolve())
