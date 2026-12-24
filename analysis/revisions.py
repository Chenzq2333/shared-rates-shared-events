"""Draw the model revisions and the final forecast from the fitted models."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))

import draw_forecast
import draw_overview


if __name__ == "__main__":
    draw_overview.draw(ROOT)
    draw_forecast.draw(ROOT)
