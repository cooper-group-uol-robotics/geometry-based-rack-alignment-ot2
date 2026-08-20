"""
Nine-panel figure of the direct gradient edge pipeline.

Shows every stage of the method in robot/perception/rack_edge_gradient.py:
the input frame, the gradient magnitude, the row-energy profile and its peak,
the search band, the per-column ridge, the raw and smoothed strength profiles,
the adaptive threshold and detected step, and the resulting corner.

    python examples/make_edge_pipeline_figure.py examples/images/rack_on_background.png

Runs on the whole frame, which is how this method is defined: it excludes the
image margins itself by searching only rows 0.10H to 0.90H. Add --crop to
restrict it to the same region the segmented method uses, which is a way to
see how much the background outside that region is costing you.

Writes a 300 dpi PNG and a PDF into examples/output/.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "robot"))

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import PowerNorm

from config import (RACK_CROP_BOTTOM, RACK_CROP_LEFT,  # noqa: E402
                    RACK_CROP_RIGHT, RACK_CROP_TOP)
from perception.rack_edge_gradient import (  # noqa: E402
    BAND_HALF, extract_ridge, find_step)

# ---------------- colors (Okabe-Ito, colorblind-safe) ----------------
C_BLUE       = "#0072B2"
C_ORANGE     = "#E69F00"
C_SKY        = "#56B4E9"
C_VERMILLION = "#D55E00"
C_GREEN      = "#009E73"
C_GRAY       = "#8C8C8C"
C_BAND       = "#0080FF"   # search-band box (azure: distinct from orange ridge)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGE = os.path.join(HERE, "images", "rack_on_background.png")
OUTPUT_DIR = os.path.join(HERE, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUT_BASE = os.path.join(OUTPUT_DIR, "edge_pipeline_figure")

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.framealpha": 0.85,
    "legend.edgecolor": "0.8",
})


def panel_title(ax, letter, text):
    ax.set_title(rf"$\bf{{({letter})}}$ {text}", loc="left", pad=6)


# ============================================================
#                       build the figure
# ============================================================

def build_figure(image_path, out_base, formats=(".png", ".pdf"), crop=False):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    # This method runs on the whole frame. The crop belongs to the segmented
    # method, where it removes the mask boundary at the image margins. Pass
    # crop=True only to see what restricting the search region would do.
    if crop:
        h, w = img_bgr.shape[:2]
        img_bgr = img_bgr[RACK_CROP_TOP:h - RACK_CROP_BOTTOM,
                          RACK_CROP_LEFT:w - RACK_CROP_RIGHT]
        print(f"cropped to [{RACK_CROP_TOP}:{h - RACK_CROP_BOTTOM}, "
              f"{RACK_CROP_LEFT}:{w - RACK_CROP_RIGHT}]")
    else:
        print("full frame, as the method is defined")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H, W = img_rgb.shape[:2]

    d = extract_ridge(img_bgr)
    ridge, strengths = d["ridge"], d["strengths"]
    top, bot, peak = d["top"], d["bottom"], d["peak"]

    st = find_step(strengths)
    step_x, s_smooth = st["step_x"], st["smoothed"]
    low_p, high_p, thr = st["low"], st["high"], st["threshold"]
    left_end, right_start = st["left_end"], st["right_start"]

    corner_idx = int(np.argmin(np.abs(ridge[:, 0] - step_x)))
    corner_x, corner_y = ridge[corner_idx]

    x_vals = np.arange(len(s_smooth))

    fig, axs = plt.subplots(3, 3, figsize=(18, 11.4),
                            constrained_layout=True)
    fig.set_constrained_layout_pads(h_pad=0.25, w_pad=0.15)

    # ---------- (a) input frame ----------
    ax = axs[0, 0]
    ax.imshow(img_rgb)
    ax.axis("off")
    panel_title(ax, "a", "Input RGB frame")

    # ---------- (b) gradient magnitude ----------
    ax = axs[0, 1]
    im = ax.imshow(d["magnitude"], cmap="magma", norm=PowerNorm(0.4))
    ax.axis("off")
    panel_title(ax, "b", r"Gradient magnitude $|\nabla I|$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.033, pad=0.02,
                        ticks=[0, 100, 200, 300])
    cbar.ax.tick_params(labelsize=9)

    # ---------- (c) row-energy profile ----------
    ax = axs[0, 2]
    rows = np.arange(H)
    ax.fill_betweenx(rows, 0, d["row_energy"], color=C_GREEN, alpha=0.85)
    ax.axhline(peak, color=C_VERMILLION, ls="--", lw=1.6)
    ax.annotate(f"peak row $y_p$ = {peak}", xy=(0.98, peak + 95),
                xycoords=("axes fraction", "data"),
                ha="right", va="top", color=C_VERMILLION, fontsize=13,
                bbox=dict(facecolor="white", alpha=0.85,
                          edgecolor="none", pad=2))
    ax.set_ylim(H, 0)
    ax.set_xlim(left=0)
    ax.set_xlabel("row energy $E(y)$")
    ax.set_ylabel("image row $y$ (px)")
    panel_title(ax, "c", "Row-energy profile")

    # ---------- (d) search band ----------
    ax = axs[1, 0]
    ax.imshow(img_rgb)
    ax.add_patch(mpatches.Rectangle((0, top), W - 1, bot - top,
                                    fill=False, edgecolor=C_BAND, lw=3.0))
    ax.axis("off")
    panel_title(ax, "d", f"Search band ($y_p\\,\\pm\\,{BAND_HALF}$ px)")

    # ---------- (e) ridge in band ----------
    ax = axs[1, 1]
    ax.imshow(img_rgb)
    ax.add_patch(mpatches.Rectangle((0, top), W - 1, bot - top,
                                    fill=False, edgecolor=C_BAND, lw=2.2))
    ax.plot(ridge[:, 0], ridge[:, 1], color=C_VERMILLION, lw=1.6)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    panel_title(ax, "e", "Strongest edge per column (ridge)")

    # ---------- (f) raw strength profile ----------
    ax = axs[1, 2]
    ax.plot(strengths, color=C_VERMILLION, lw=0.8)
    ax.set_xlabel("image column $x$ (px)")
    ax.set_ylabel("edge strength")
    panel_title(ax, "f", "Raw column edge strength $S(x)$")

    # ---------- (g) smoothed curve + plateaus ----------
    ax = axs[2, 0]
    ax.plot(x_vals, s_smooth, color=C_BLUE, lw=1.8,
            label=r"smoothed $\tilde{S}(x)$")
    ax.axvspan(0, left_end, color=C_SKY, alpha=0.18,
               label="background region")
    ax.axvspan(right_start, len(s_smooth), color=C_ORANGE, alpha=0.18,
               label="rack region")
    ax.hlines(low_p, 0, left_end, colors=C_SKY, ls="--", lw=2.2,
              label=f"$S_{{low}}$ = {low_p:.0f}")
    ax.hlines(high_p, right_start, len(s_smooth), colors=C_ORANGE,
              ls="--", lw=2.2, label=f"$S_{{high}}$ = {high_p:.0f}")
    ax.set_xlabel("image column $x$ (px)")
    ax.set_ylabel("edge strength")
    ax.set_ylim(top=float(s_smooth.max()) * 1.32)
    panel_title(ax, "g", "Smoothed curve and plateaus")
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0)

    # ---------- (h) threshold + detected step ----------
    ax = axs[2, 1]
    ax.plot(x_vals, s_smooth, color=C_BLUE, lw=1.8,
            label=r"smoothed $\tilde{S}(x)$")
    ax.axhline(thr, color="black", ls=":", lw=1.8,
               label=rf"threshold $\tau$ = {thr:.0f}")
    ax.axvline(step_x, color=C_VERMILLION, lw=2.0, ymax=0.72,
               label=f"detected step $x^*$ = {step_x}")
    ax.set_xlabel("image column $x$ (px)")
    ax.set_ylabel("edge strength")
    ax.set_ylim(top=float(s_smooth.max()) * 1.32)
    panel_title(ax, "h", "Threshold crossing")
    ax.legend(loc="upper right", ncol=2, columnspacing=1.0)

    # ---------- (i) final detection ----------
    ax = axs[2, 2]
    ax.imshow(img_rgb)
    ax.plot(ridge[:, 0], ridge[:, 1], color=C_VERMILLION, lw=1.6)
    ax.plot([step_x, step_x], [top - 90, bot + 90], color=C_GREEN, lw=2.0)
    ax.plot(corner_x, corner_y, "o", ms=13, mfc=C_VERMILLION,
            mec="white", mew=1.8, zorder=5)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    panel_title(ax, "i", "Detected rack corner (dot)")

    for ext in formats:
        fig.savefig(out_base + ext, dpi=300, bbox_inches="tight")
        print("Saved:", out_base + ext)
    plt.close(fig)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--crop"]
    crop = "--crop" in sys.argv[1:]
    image_path = args[0] if args else DEFAULT_IMAGE
    out_base = OUT_BASE + "_cropped" if crop else OUT_BASE
    build_figure(image_path, out_base, crop=crop)
