"""Compare the default Shunning run with the saved output of ir_dynamics_with_AAs.nb."""

from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "src" / "main_paper"))

import simplex_plots as plots
import simplex_study as study


def compare(label, actual, expected, tolerance):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance, equal_nan=False)
    print(f"{label}: largest absolute difference {np.max(np.abs(actual - expected)):.2e}")


if __name__ == "__main__":
    # The notebook stores the points and arrows as PointBox and ArrowBox.
    # The three scalar columns come from matching each point's RGBColor
    # to the linear segments of its saved BarLegend color scale.
    reference = np.loadtxt(here / "simplex_SH_AA4.csv", delimiter=",", skiprows=1)
    statDist = study.StationaryDistStrategy()
    gradients, reputations, cooperation, stationary = study.simplexValues(statDist)
    points = np.asarray(study.possibleAAstates) @ plots.transformMatrix
    vectors = plots.vectorField(points, gradients @ plots.transformMatrix)
    normalized = (stationary - stationary.min()) / np.ptp(stationary)

    np.testing.assert_equal(len(statDist), 4753)
    np.testing.assert_equal(len(study.notpossibleAAstates), 26)
    np.testing.assert_allclose([statDist.sum(), stationary.sum()], 1, rtol=0, atol=1e-12)
    compare("Point coordinates", points, reference[:, :2], 1e-9)
    compare("Average reputation", reputations, reference[:, 2], 1e-5)
    compare("Average cooperation", cooperation, reference[:, 3], 1e-5)
    compare("Rescaled stationary distribution", normalized, reference[:, 4], 1e-5)
    compare("Arrow displacements", vectors, reference[:, 5:], 1e-5)
    compare("Cooperation index", study.coopIndex(statDist), 0.11588281562383765, 1e-6)
