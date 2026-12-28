import os

import matplotlib.pyplot as plt
import numpy as np

import utils

# Set norms and AA strategy used
sn_tags = ["IS", "SS", "SH", "SJ"]
aa_strat = "Disc"

axisTitles = ["Execution Error, ε", "Assignment Error, α", "Assessment Error, χ"]

# Set line titles
lineTitles = ["A = 0", "A = 8 (FSAs)", "A = 8 (G FRSAs)"]

# Set folder path
folder_title = "example_error_study_fixed"

fractions = utils.parse_float32_array(utils.getParameterValue("Plots/" + folder_title, "Error Fractions"))

plt.rcParams["font.family"] = "Arial"


def get_res_with_tag(tags: list, errorName: str) -> list:
    return [utils.processResults("Plots/" + folder_title, tag + errorName) for tag in tags]


def make_plot_folder(folder_name: str) -> str:
    # Create the path for the folder
    folder_path = os.path.join("Plots", folder_name)

    # Create the folder if it doesn't exist
    os.makedirs(folder_path, exist_ok=True)

    return folder_path


folder_path = make_plot_folder(folder_title)


# Takes 3 result arrays edited from a results.txt and plots them side by side using a common label and a more readable format
def plot_three_coop_indexes(results: list, sn_tag: str, fractions_error: list, axisTitles: list, lineTitles: list, folder_path: str, line_color_default: tuple):
    # the same color, but darker for each line
    line_colors = [tuple(factor * x for x in line_color_default) for factor in (1, 0.7, 0.1)]

    fig, axes = plt.subplots(1, 3, figsize=(16, 3.4))

    for i in range(len(results)):
        # Create a single plot for each result
        ax = axes[i]
        res = results[i]

        for v in range(len(res)):
            # processResults gives a list of lines, more than one if the study was run several times
            for values in res[v]:
                ax.plot(fractions_error, values, label=lineTitles[v], color=line_colors[v], linewidth=2, marker="o", markersize=6, markeredgewidth=0)

        tick_positions = [1e-4, 1e-3, 1e-2, 0.1, 0.5]
        tick_labels = ["1e-4", "1e-3", "1e-2", "0.1", "0.5"]
        ax.set_xscale("log")
        ax.set_xticks(tick_positions, tick_labels)
        ax.set_xticks([], minor=True)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlim(min(tick_positions), max(tick_positions) + 0.02)
        ax.set_ylim(0, 1)
        ax.set_xlabel(axisTitles[i], fontsize=20)
        ax.tick_params(labelsize=10)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel(r"Cooperation Index, $\mathit{I}$", fontsize=20)
        else:
            ax.set_yticklabels([])
        if i == len(results) - 1:
            ax.legend(loc="center left", fontsize=10)

    fig.tight_layout()

    # Save the plot inside the folder
    plot_path = os.path.join(folder_path, f"error{sn_tag}_plot.png")
    fig.savefig(plot_path, dpi=1000)


for sn_index in range(len(sn_tags)):
    sn_tag = sn_tags[sn_index]
    tags = [aa_strat + ":" + sn_tag + "_NoAAs", aa_strat + ":" + sn_tag + "_AAs", aa_strat + ":" + sn_tag + "_FRAAs"]

    results = [get_res_with_tag(tags, "ExecError"), get_res_with_tag(tags, "AssignError"), get_res_with_tag(tags, "AssessError")]

    colors = [(0.3686, 0.5059, 0.7098), (0.8784, 0.6118, 0.1412), (0.5608, 0.6902, 0.1961), (0.9216, 0.3843, 0.2078)]

    plot_three_coop_indexes(results, sn_tag, fractions, axisTitles, lineTitles, folder_path, colors[sn_index])
