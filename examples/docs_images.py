"""Scaling figure and social preview image, from results/bench.csv and docs/orbitshare_insertion.png.

Run after examples/insertion_figure.py: python examples/docs_images.py
Outputs: docs/orbitshare_scaling.png, docs/orbitshare_social_preview.png (1280 x 640 px)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
STYLE = {  # backend: (label, colour)
    "numpy_f64": ("NumPy, float64", "#f47230"),
    "jax_f64": ("JAX jit, float64", "#257de0"),
    "jax_f32": ("JAX jit, float32", "#00b894"),
}


def scaling() -> None:
    with (ROOT / "results" / "bench.csv").open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    for backend, (label, colour) in STYLE.items():
        sel = [r for r in rows if r["backend"] == backend]
        ax.plot(
            [int(r["pairs"]) for r in sel], [float(r["median_s"]) for r in sel], "o-", color=colour, lw=2.2, label=label
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Satellite pairs screened")
    ax.set_ylabel("Median run time (s)")
    ax.set_title("Closed-form screening time against pair count (Apple M1 Pro, CPU)", loc="left", fontsize=10)
    ax.legend(frameon=False)
    ax.grid(color="#e4e4e4", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS / "orbitshare_scaling.png")


def social_preview() -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor="white")
    fig.text(0.05, 0.86, "orbitshare", fontsize=44, fontweight="bold", color="#191919", va="center")
    fig.text(
        0.05,
        0.77,
        "Conjunction screening and slot insertion for shared LEO shells, in JAX",
        fontsize=16,
        color="#555555",
        va="center",
    )
    ax = fig.add_axes((0.03, 0.04, 0.94, 0.64))
    ax.imshow(mpimg.imread(DOCS / "orbitshare_insertion.png"))
    ax.axis("off")
    fig.savefig(DOCS / "orbitshare_social_preview.png")


if __name__ == "__main__":
    scaling()
    social_preview()
