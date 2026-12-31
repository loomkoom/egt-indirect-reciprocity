import os

import matplotlib.pyplot as plt
import numpy as np

import utils

# Copy of norm_plots.py, for the results of diff_norm_study.py
# CHANGED: the grid is now: every norm for the humans (columns) against every norm for the AAs (rows) 
# the cells where both norms are the same are the results from the paper, they get a red outline
# each cell gets one cooperation index for every amount of AAs: A = 0, 4 and 8 (one plot each)

# Set norms and AA strategy used
aa_strat = "Disc"

# CHANGED: the axes are now the two norms
axisTitles = ["Human norm", "AA norm"]

# CHANGED: corner_tags is removed, the axes now show the names of the norms
# corner_tags = {(0.0, 0.0): "SH", (1.0, 0.0): "IS", (0.0, 1.0): "SJ", (1.0, 1.0): "SS"}

# Set folder path
# CHANGED: the folder of diff_norm_study
folder_title = "diff_norm_study"

# CHANGED: the names of the norms are read as text instead of the norm values as numbers
human_norms = utils.getParameterValue("Plots/" + folder_title, "Human norms").split(", ")
AA_norms = utils.getParameterValue("Plots/" + folder_title, "AA norms").split(", ")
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
# CHANGED: the arguments human_norms and AA_norms (lists of names) replace norm_values
def plot_norm_coop_indexes(grids: list, human_norms: list, AA_norms: list, axisTitles: list, plotTitles: list, folder_path: str):
    fig, axes = plt.subplots(1, len(grids), figsize=(20, 6))

    for i in range(len(grids)):
        # Create a single plot for each grid
        ax = axes[i]
        grid = grids[i]

        if i == len(grids) - 1:
            # the difference can be negative
            im = ax.imshow(grid, origin="upper", cmap="RdBu", vmin=-1, vmax=1)
        else:
            im = ax.imshow(grid, origin="upper", cmap="viridis", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # write the value in each cell
        # CHANGED: rows are the norms of the AAs and columns the norms of the humans (corner names are removed)
        # added: a red outline around the cells where both norms are the same (= the results of the paper)
        for yi in range(len(AA_norms)):
            for xi in range(len(human_norms)):
                value = grid[yi, xi]
                text = f"{value:.2f}"
                if AA_norms[yi] == human_norms[xi]:
                    ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2.5))
                if i == len(grids) - 1:
                    text_color = "white" if abs(value) > 0.6 else "black"
                else:
                    text_color = "white" if value < 0.5 else "black"
                ax.text(xi, yi, text, ha="center", va="center", color=text_color, fontsize=9)

        # CHANGED: the ticks are the names of the norms
        ax.set_xticks(range(len(human_norms)), human_norms)
        ax.set_yticks(range(len(AA_norms)), AA_norms)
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


# CHANGED: grids[f][yi, xi] is the cooperation index when the humans are judged by norm xi and the AAs by norm yi, for the fraction of AAs f
grids = []
for f in range(len(fractions)):
    grids.append(np.zeros((len(AA_norms), len(human_norms))))

for yi in range(len(AA_norms)):
    for xi in range(len(human_norms)):
        tag = aa_strat + ":humans=" + human_norms[xi] + ", AAs=" + AA_norms[yi]
        # processResults gives a list of lines, more than one if the study was run several times, the last one is used
        values = get_res_with_tag([tag], "")[0][-1]
        for f in range(len(fractions)):
            grids[f][yi, xi] = values[f]

grids.append(grids[-1] - grids[0])

# CHANGED: human_norms and AA_norms instead of norm_values
plot_norm_coop_indexes(grids, human_norms, AA_norms, axisTitles, plotTitles, folder_path)