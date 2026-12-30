import os

import matplotlib.pyplot as plt
import numpy as np

import utils

# Copy of error_plots.py, for the results of downsampling_study.py
# A point is drawn as an open circle when A * Z' / Z is not a whole number: the number of AAs in the reduced population
# then has to be rounded, so the point mixes the effect of Z' with the effect of that rounding.
# Invalid values (below 0 or above 1, the cooperation index is a fraction) are listed in the terminal

# Draw a point as an open circle when the number of AAs in the reduced population has to be rounded
mark_rounded_points = True

# Set norms and AA strategy used
sn_labels = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging"]
aa_strat = "Disc"

axisTitle = r"Reduced population, $Z'$"

# Set line titles
lineTitles = sn_labels

# Rows of the plot
imitAAs = [True]

# Set folder path
folder_title = "downsampling_study"

pop_samples = utils.parse_float32_array(utils.getParameterValue("Plots/" + folder_title, "Population Sample Sizes"))
fractions = utils.parse_float32_array(utils.getParameterValue("Plots/" + folder_title, "Fractions"))
popsize = int(utils.getParameterValue("Plots/" + folder_title, "Population Size"))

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


def is_whole(nAAs: int, pop_sample: float) -> bool:
    if not mark_rounded_points:
        return True
    x = nAAs * pop_sample / popsize
    return abs(x - round(x)) < 1e-6


# Takes the result arrays edited from a results.txt and plots them in a grid (rows: imitation of AAs, columns: fraction of AAs)
def plot_downsampling_coop_indexes(results: list, pop_samples: list, axisTitle: str, lineTitles: list, folder_path: str, line_colors: list):
    fig, axes = plt.subplots(len(results), len(results[0]), figsize=(24, 4 * len(results)), squeeze=False)

    for r in range(len(results)):
        for i in range(len(results[r])):
            # Create a single plot for each result
            ax = axes[r, i]
            res = results[r][i]
            nAAs = round(popsize * fractions[i])

            for v in range(len(res)):
                # processResults gives a list of lines, more than one if the study was run several times
                for n, values in enumerate(res[v]):
                    bad = [round(float(x), 4) for x in values if x < 0 or x > 1]
                    if bad:
                        print(f"INVALID values (outside [0, 1]) for {lineTitles[v]}, A = {nAAs}: {bad}")
                    ax.plot(pop_samples, values, label=lineTitles[v] if n == 0 else None, color=line_colors[v], linewidth=2)
                    for zs, value in zip(pop_samples, values):
                        whole = is_whole(nAAs, zs)
                        ax.plot(zs, value, marker="o", markersize=6, linestyle="none", color=line_colors[v],
                                markerfacecolor=line_colors[v] if whole else "white", markeredgewidth=0 if whole else 1.5)

            ax.axvline(25, color="gray", linestyle="--", linewidth=1)
            ax.set_xticks(pop_samples)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
            ax.set_xlim(min(pop_samples) - 2, max(pop_samples) + 2)
            ax.set_ylim(0, 1)
            ax.tick_params(labelsize=10)
            ax.grid(alpha=0.3)
            if r == 0:
                ax.set_title("A = " + str(nAAs), fontsize=20)
            if r == len(results) - 1:
                ax.set_xticklabels([f"{int(z)}" for z in pop_samples], fontsize=10)
                ax.set_xlabel(axisTitle, fontsize=20)
            else:
                ax.set_xticklabels([])
            if i == 0:
                ax.set_ylabel("Imit AAs = " + str(imitAAs[r]) + "\n" + r"Cooperation Index, $\mathit{I}$", fontsize=20)
            else:
                ax.set_yticklabels([])
            if r == 0 and i == len(results[r]) - 1:
                ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=10)

    if mark_rounded_points:
        fig.text(0.5, 0.005, "Open circle: the number of AAs in the reduced population is rounded (A * Z' / Z is not a whole number). Dashed line: Z' = 25, the value in the paper's code.",
                 ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    # Save the plot inside the folder
    plot_path = os.path.join(folder_path, "downsampling_plot.png")
    fig.savefig(plot_path, dpi=300)


results = []
for imit in imitAAs:
    results_row = []
    for fraction in fractions:
        tags = [aa_strat + ":" + sn_label + "_" + str(round(popsize * fraction)) + "AAs" for sn_label in sn_labels]
        results_row.append(get_res_with_tag(tags, "_imit" + str(imit)))
    results.append(results_row)

colors = [(0.3686, 0.5059, 0.7098), (0.8784, 0.6118, 0.1412), (0.5608, 0.6902, 0.1961), (0.9216, 0.3843, 0.2078)]

plot_downsampling_coop_indexes(results, pop_samples, axisTitle, lineTitles, folder_path, colors)
