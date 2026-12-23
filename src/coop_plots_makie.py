import os

import matplotlib.pyplot as plt
import numpy as np

import utils

# This alternative plot code is used to present only 1 setting
# (the julia version uses the Makie library, here it is just matplotlib)

line_colors = [(0.3686, 0.5059, 0.7098), (0.8784, 0.6118, 0.1412), (0.5608, 0.6902, 0.1961), (0.9216, 0.3843, 0.2078), (0.5, 0.5, 0.5)]
markerTypes = ["o", "s", "D", "P", "^", "X", "|"]
letter_labels = ["a)", "b)", "c)", "d)", "e)", "f)", "g)", "h)"]
SN_labels = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging", "All Good"]

# Set folder name here
foldername = "example_coop_study"

# Obtain values from the folder
fractions = utils.parse_float32_array(utils.getParameterValue(f"Plots/{foldername}/", "Fractions"))
# < instead of <= for the same reason as in coop_plots.py
fractions = [x for x in fractions if x < 0.6]
results = utils.processResults(f"Plots/{foldername}/", "Disc")


def plot_single_coop_indexes(results: list, x_axis_scale: list, title: str, letter: str, folder_path: str, filename: str, keepLeg: bool, x_axistitle: str = "Fraction of Artificial Agents"):
    # Make plot folder
    plot_path = os.path.join("Plots", folder_path)
    os.makedirs(plot_path, exist_ok=True)

    addedHeight = 20 if title != "" else 0
    # 72 points in an inch, so the font sizes are the same as in the 700x400 julia figure
    fig, ax = plt.subplots(figsize=(700 / 72, (400 + addedHeight) / 72), facecolor="none")

    shown_results = [res[:len(x_axis_scale)] for res in results]
    for v in range(len(shown_results)):
        # Add lines incrementally for each norm
        ax.plot(x_axis_scale, shown_results[v], linewidth=3, label=SN_labels[v], color=line_colors[v], marker=markerTypes[v], markersize=11, markeredgewidth=0, clip_on=False)

    ax.set_title(title, fontsize=24)
    ax.set_xlabel(x_axistitle, fontsize=24)
    ax.set_ylabel("Cooperation Index, I", fontsize=24)
    ax.tick_params(labelsize=20)
    ax.set_xticks(np.arange(0, max(x_axis_scale), 0.1))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.minorticks_on()
    ax.grid(alpha=0.3)

    # small margins around the data
    min_result, max_result = np.min(shown_results), np.max(shown_results)
    y_margin = 0.06 * (max_result - min_result)
    ax.set_xlim(0, 1.01 * max(x_axis_scale))
    ax.set_ylim(min_result - y_margin, max_result + y_margin)

    if keepLeg:
        ax.legend(title="Social Norms", loc="lower right")

    ax.annotate(letter, (1, 1), xycoords="axes fraction", xytext=(-585, -2), textcoords="offset points", ha="left", va="top", fontsize=24, fontweight="bold")
    fig.tight_layout()

    # Save the plot inside the folder
    final_path = os.path.join(plot_path, filename + "_coop_index.pdf")
    fig.savefig(final_path)


plot_single_coop_indexes(results, fractions, "", "", foldername, "final", True)
