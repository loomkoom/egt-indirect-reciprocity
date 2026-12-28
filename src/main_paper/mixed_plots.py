import os

import matplotlib.pyplot as plt
import numpy as np

import utils

# Copy of norm_plots.py, for the results of mixed_study.py
# Each cell is a population with a number of good (Disc) AAs and a number of bad (AllD) AAs

# Set norms used
sn_labels = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging", "All Good"]
sn_tags = ["IS", "SS", "SH", "SJ", "AG"]  # for the names of the plot of each norm

axisTitles = ["Good AAs (Disc)", "Bad AAs (AllD)"]

# Rows of the plot
imitAAs = [True, False]

# Set folder path
folder_title = "mixed_study"

nGoodAAs = [int(v) for v in utils.parse_float32_array(utils.getParameterValue("Plots/" + folder_title, "Good AAs"))]
nBadAAs = [int(v) for v in utils.parse_float32_array(utils.getParameterValue("Plots/" + folder_title, "Bad AAs"))]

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


# Takes the grids edited from a results.txt and plots them as heatmaps (rows: imitation of AAs, columns: social norms)
def plot_mixed_coop_indexes(grids: list, nGoodAAs: list, nBadAAs: list, axisTitles: list, sn_labels: list, folder_path: str):
    fig, axes = plt.subplots(len(grids), len(grids[0]), figsize=(32, 12))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgrey")  # cells with too many AAs in total

    for r in range(len(grids)):
        for i in range(len(grids[r])):
            # Create a single plot for each grid
            ax = axes[r, i]
            grid = grids[r][i]

            im = ax.imshow(grid, origin="lower", cmap=cmap, vmin=0, vmax=1)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            # write the value in each cell
            for yi in range(len(nBadAAs)):
                for xi in range(len(nGoodAAs)):
                    value = grid[yi, xi]
                    if np.isnan(value):
                        continue
                    text_color = "white" if value < 0.5 else "black"
                    ax.text(xi, yi, f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=5)

            ax.set_xticks(range(len(nGoodAAs)), [str(v) for v in nGoodAAs])
            ax.set_yticks(range(len(nBadAAs)), [str(v) for v in nBadAAs])
            ax.tick_params(labelsize=8)
            if r == 0:
                ax.set_title(sn_labels[i], fontsize=20)
            if r == len(grids) - 1:
                ax.set_xlabel(axisTitles[0], fontsize=16)
            if i == 0:
                ax.set_ylabel("Imit AAs = " + str(imitAAs[r]) + "\n" + axisTitles[1], fontsize=16)
            else:
                ax.set_yticklabels([])

    fig.tight_layout()

    # Save the plot inside the folder
    plot_path = os.path.join(folder_path, "mixed_plot.png")
    fig.savefig(plot_path, dpi=300)  # error_plots uses dpi=1000, too large for a figure of 10 heatmaps


# Same as plot_mixed_coop_indexes, for one norm: the heatmaps with and without imitation of AAs side by side
def plot_mixed_one_norm(grids_norm: list, sn_label: str, sn_tag: str, nGoodAAs: list, nBadAAs: list, axisTitles: list, folder_path: str):
    fig, axes = plt.subplots(1, len(grids_norm), figsize=(16, 6.5))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgrey")  # cells with too many AAs in total

    for r in range(len(grids_norm)):
        # Create a single plot for each grid
        ax = axes[r]
        grid = grids_norm[r]

        im = ax.imshow(grid, origin="lower", cmap=cmap, vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # write the value in each cell
        for yi in range(len(nBadAAs)):
            for xi in range(len(nGoodAAs)):
                value = grid[yi, xi]
                if np.isnan(value):
                    continue
                text_color = "white" if value < 0.5 else "black"
                ax.text(xi, yi, f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=7)

        ax.set_xticks(range(len(nGoodAAs)), [str(v) for v in nGoodAAs])
        ax.set_yticks(range(len(nBadAAs)), [str(v) for v in nBadAAs])
        ax.tick_params(labelsize=10)
        ax.set_title(sn_label + ", Imit AAs = " + str(imitAAs[r]), fontsize=18)
        ax.set_xlabel(axisTitles[0], fontsize=16)
        if r == 0:
            ax.set_ylabel(axisTitles[1], fontsize=16)
        else:
            ax.set_yticklabels([])

    fig.tight_layout()

    # Save the plot inside the folder
    plot_path = os.path.join(folder_path, f"mixed{sn_tag}_plot.png")
    fig.savefig(plot_path, dpi=300)


# grids[r][i][yi, xi] is the cooperation index for imitation imitAAs[r], norm sn_labels[i], nBadAAs[yi] bad AAs and nGoodAAs[xi] good AAs
grids = []
for imit in imitAAs:
    grids_row = []
    for sn_label in sn_labels:
        grid = np.zeros((len(nBadAAs), len(nGoodAAs)))
        for yi in range(len(nBadAAs)):
            tag = "Mixed:" + sn_label + "_imit" + str(imit) + "_" + str(nBadAAs[yi]) + "BadAAs"
            # processResults gives a list of lines, more than one if the study was run several times, the last one is used
            values = get_res_with_tag([tag], "")[0][-1]
            for xi in range(len(nGoodAAs)):
                grid[yi, xi] = values[xi]
        grids_row.append(grid)
    grids.append(grids_row)

plot_mixed_coop_indexes(grids, nGoodAAs, nBadAAs, axisTitles, sn_labels, folder_path)

# one plot for each norm, as in error_plots
for sn_index in range(len(sn_labels)):
    grids_norm = [grids[r][sn_index] for r in range(len(imitAAs))]
    plot_mixed_one_norm(grids_norm, sn_labels[sn_index], sn_tags[sn_index], nGoodAAs, nBadAAs, axisTitles, folder_path)
