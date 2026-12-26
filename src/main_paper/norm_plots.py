import os

import matplotlib.pyplot as plt
import numpy as np

import utils

# Copy of error_plots.py, for the results of norm_study.py
# Each cell is the social norm (1, 0, x, y), the corners are the four main norms

# Set norms and AA strategy used
aa_strat = "Disc"

axisTitles = ["Good after helping a Bad, x", "Good after refusing a Bad, y"]

# Names of the corners of the grid, (x, y): name
corner_tags = {(0.0, 0.0): "SH", (1.0, 0.0): "IS", (0.0, 1.0): "SJ", (1.0, 1.0): "SS"}

# Set folder path
folder_title = "norm_study"

norm_values = utils.parse_float32_array(utils.getParameterValue("Plots/" + folder_title, "Norm values"))
fractions = utils.parse_float32_array(utils.getParameterValue("Plots/" + folder_title, "Fractions"))
popsize = int(utils.getParameterValue("Plots/" + folder_title, "Population Size"))

# Set plot titles
plotTitles = ["A = " + str(round(popsize * f)) for f in fractions] + ["Difference (A = " + str(round(popsize * fractions[-1])) + ") - (A = 0)"]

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


# Takes the grids edited from a results.txt and plots them side by side as heatmaps, the last one is the difference
def plot_norm_coop_indexes(grids: list, norm_values: list, axisTitles: list, plotTitles: list, folder_path: str):
    fig, axes = plt.subplots(1, len(grids), figsize=(16, 5))

    for i in range(len(grids)):
        # Create a single plot for each grid
        ax = axes[i]
        grid = grids[i]

        if i == len(grids) - 1:
            # the difference can be negative
            im = ax.imshow(grid, origin="lower", cmap="RdBu", vmin=-1, vmax=1)
        else:
            im = ax.imshow(grid, origin="lower", cmap="viridis", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # write the value in each cell, and the name of the corner norms
        for yi in range(len(norm_values)):
            for xi in range(len(norm_values)):
                value = grid[yi, xi]
                text = f"{value:.2f}"
                if (norm_values[xi], norm_values[yi]) in corner_tags:
                    text = corner_tags[(norm_values[xi], norm_values[yi])] + "\n" + text
                if i == len(grids) - 1:
                    text_color = "white" if abs(value) > 0.6 else "black"
                else:
                    text_color = "white" if value < 0.5 else "black"
                ax.text(xi, yi, text, ha="center", va="center", color=text_color, fontsize=9)

        ax.set_xticks(range(len(norm_values)), [str(v) for v in norm_values])
        ax.set_yticks(range(len(norm_values)), [str(v) for v in norm_values])
        ax.set_title(plotTitles[i], fontsize=16)
        ax.set_xlabel(axisTitles[0], fontsize=16)
        ax.tick_params(labelsize=10)
        if i == 0:
            ax.set_ylabel(axisTitles[1], fontsize=16)
        else:
            ax.set_yticklabels([])

    fig.tight_layout()

    # Save the plot inside the folder
    plot_path = os.path.join(folder_path, "norm_plot.png")
    fig.savefig(plot_path, dpi=300)  # error_plots uses dpi=1000, too large for a figure of 3 heatmaps


# grids[f][yi, xi] is the cooperation index of the norm (1, 0, x, y) for the fraction of AAs f
grids = []
for f in range(len(fractions)):
    grids.append(np.zeros((len(norm_values), len(norm_values))))

for yi in range(len(norm_values)):
    for xi in range(len(norm_values)):
        tag = aa_strat + ":(1, 0, " + str(norm_values[xi]) + ", " + str(norm_values[yi]) + ")"
        # processResults gives a list of lines, more than one if the study was run several times, the last one is used
        values = get_res_with_tag([tag], "")[0][-1]
        for f in range(len(fractions)):
            grids[f][yi, xi] = values[f]

grids.append(grids[-1] - grids[0])

plot_norm_coop_indexes(grids, norm_values, axisTitles, plotTitles, folder_path)
