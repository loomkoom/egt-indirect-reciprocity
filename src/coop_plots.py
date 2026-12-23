import os

import matplotlib.pyplot as plt
import numpy as np

import utils

# Up to 3 result files can be used simultaneously

# Default way for 3 plots
# Set folder paths here
foldername_1 = "Plots/example_coop_study/"
foldername_2 = ""
foldername_3 = ""

disc_baseline = utils.processResults(foldername_1, "Disc")
# disc_fixed_g = utils.processResults(foldername_2, "Disc")
# disc_fixed_b = utils.processResults(foldername_3, "Disc")

# Put all used results here
results = [disc_baseline]

# Set titles for each plot, and folder where to store final results
titles = ["FSA", "G FRSAs", "B FRSAs"]
folder_title = "example_coop_plots_combined"

fractions = utils.parse_float32_array(utils.getParameterValue(foldername_1, "Fractions"))
# Only show up to 0.6 AAs. The julia code has <= 0.6, but its Float32 0.6 is a bit larger than 0.6 so that point is not shown
fractions = [x for x in fractions if x < 0.6]

plt.rcParams["font.family"] = "Arial"


def make_plot_folder(folder_name: str) -> str:
    # Create the path for the folder
    folder_path = os.path.join("Plots", folder_name)

    # Create the folder if it doesn't exist
    os.makedirs(folder_path, exist_ok=True)

    return folder_path


# Takes 3 result arrays edited from a results.txt and plots them side by side using a common label and a more readable format
def plot_three_coop_indexes(results: list, fractions_AAs: list, subplot_titles: list, folder_name: str):
    folder_path = make_plot_folder(folder_name)

    line_colors = [(0.3686, 0.5059, 0.7098), (0.8784, 0.6118, 0.1412), (0.5608, 0.6902, 0.1961), (0.9216, 0.3843, 0.2078), (0.5, 0.5, 0.5)]
    markerTypes = ["o", "s", "v", "^", "D"]
    SN_labels = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging", "All Good"]

    fig, axes = plt.subplots(1, len(results), figsize=(16 * len(results) / 2.5, 3.4), squeeze=False)

    for i in range(len(results)):
        # Create a single plot for each result
        ax = axes[0, i]
        res = results[i]

        for v in range(len(res)):
            # Add lines incrementally for each norm
            ax.plot(fractions_AAs, res[v][:len(fractions_AAs)], label=SN_labels[v], color=line_colors[v], linewidth=2, marker=markerTypes[v], markersize=8, markeredgewidth=0)

        ax.set_title(subplot_titles[i])
        ax.set_xlabel("Fraction of Artificial Agents", fontsize=20)
        ax.set_xticks(np.arange(0, max(fractions_AAs) + 0.04, 0.1))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlim(0, max(fractions_AAs) + 0.02)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=12)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel(r"Cooperation Index, $\mathit{I}$", fontsize=20)
        else:
            ax.set_yticklabels([])
        if i == len(results) - 1:
            ax.legend(loc="lower right", fontsize=11)

    fig.tight_layout()

    # Save the plot inside the folder
    plot_path = os.path.join(folder_path, "resulting_plot_noimitnew.png")
    fig.savefig(plot_path, dpi=1000)


plot_three_coop_indexes(results, fractions, titles, folder_title)
