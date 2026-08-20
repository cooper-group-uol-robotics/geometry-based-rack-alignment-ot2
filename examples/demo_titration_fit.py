"""
Recover the indicator-transition volume from one titration curve.

This is the analysis end of the deployment: given the mean hue of the four
replicate wells at each NaOH addition, find the volume at which methyl orange
turns, and convert that to an HCl concentration.

    python examples/demo_titration_fit.py

    python examples/demo_titration_fit.py --csv path/to/titration_result.csv \
        --naoh 250 --nominal 70

The shipped curve is Round 4, Sample 1 of the analysed run: the sample the
thesis uses to illustrate the fit. Running it as-is should print 28.1 uL and
70.2 mM against a nominal 70 mM, which is the number in the chapter.

The fit is deliberately piecewise. Hue sits flat while the acid is in excess,
swings over one or two additions, then flattens again once the indicator has
turned; no single curve describes that well. So a fourth-order polynomial
takes the rising part and a straight line takes the plateau, and where they
cross is the transition. The polynomial is also given the first point past the
crossing, which pins its top end to the post-transition colour instead of
letting it run away.

The volume is only searched between the last point below the threshold and
two points past it, so the answer is always inside the range where the colour
actually changed.

Note this is the indicator transition, not the stoichiometric equivalence
point: methyl orange turns around pH 3.1-4.4, which is before equivalence in
a strong acid-strong base titration.
"""

import argparse
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "data", "titration_round4_sample1.csv")

# Hue angle separating the red and yellow regions. Fixed across the whole
# deployment, chosen from the observed colour range rather than tuned per run.
HUE_THRESHOLD = 50.0

POLY_ORDER = 4
SAMPLE_VOLUME_UL = 100.0


def read_curve(path):
    """Return (volumes, mean hue) from a titration_result.csv."""
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    volumes = np.array([float(r["vol"]) for r in rows])
    hue = np.array([float(r["mean_hue"]) for r in rows])
    return volumes, hue


def transition_volume(volumes, hue, threshold=HUE_THRESHOLD):
    """
    Volume at which the fitted rising curve meets the fitted plateau.

    Returns (volume, polynomial, line, crossing index). Raises ValueError if
    the curve never crosses, which in practice means the titration ran out of
    range before the indicator turned.
    """
    above = np.flatnonzero(hue > threshold)
    if above.size == 0:
        raise ValueError(f"hue never exceeds {threshold}; no transition")
    c = int(above[0])
    if c == 0:
        raise ValueError("already above threshold at zero volume")

    rising_idx = list(range(0, c))
    if c + 1 < len(volumes):
        rising_idx.append(c + 1)

    poly = np.polyfit(volumes[rising_idx], hue[rising_idx], POLY_ORDER)
    line = np.polyfit(volumes[c:], hue[c:], 1)

    lo = volumes[c - 1]
    hi = volumes[min(c + 2, len(volumes) - 1)]
    xs = np.linspace(lo, hi, 20001)
    diff = np.polyval(poly, xs) - np.polyval(line, xs)

    crossings = np.flatnonzero(np.diff(np.sign(diff)))
    if crossings.size == 0:
        raise ValueError("fitted curves do not intersect in the search window")

    return float(xs[crossings[0]]), poly, line, c


def concentration(volume_ul, naoh_mm, sample_ul=SAMPLE_VOLUME_UL):
    """HCl concentration from the transition volume, one-to-one stoichiometry."""
    return naoh_mm * volume_ul / sample_ul


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--naoh", type=float, default=250.0,
                   help="NaOH concentration chosen by pre-estimation, mM")
    p.add_argument("--nominal", type=float, default=70.0,
                   help="nominal HCl concentration, for comparison only")
    a = p.parse_args()

    volumes, hue = read_curve(a.csv)
    print(f"{os.path.basename(a.csv)}: {len(volumes)} additions, "
          f"{volumes[0]:.0f} to {volumes[-1]:.0f} uL")
    print(f"hue {hue.min():.1f} -> {hue.max():.1f}, threshold {HUE_THRESHOLD:.0f}")

    volume, _poly, _line, c = transition_volume(volumes, hue)
    print(f"first crossing after {volumes[c]:.0f} uL")
    print(f"\nV_ind          {volume:.1f} uL")

    est = concentration(volume, a.naoh)
    print(f"C_HCl (fitted) {est:.1f} mM   with {a.naoh:.0f} mM NaOH")
    print(f"C_HCl (nominal){a.nominal:.1f} mM")
    print(f"error          {est - a.nominal:+.1f} mM")

    print("\nThe nominal value is not used anywhere in the fit; the samples "
          "were processed as unknowns and compared only afterwards.")


if __name__ == "__main__":
    main()
