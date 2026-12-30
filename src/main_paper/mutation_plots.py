import os

import matplotlib.pyplot as plt
import numpy as np

import utils

# Copy of error_plots.py, for the results of mutation_study.py
# Invalid values (below 0 or above 1, the cooperation index is a fraction) are listed in the terminal

# Set norms and AA strategy used
sn_labels = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging"]
aa_strat = "Disc"

axisTitle = r"Mutation chance, $\gamma$"

# Set line titles
lineTitles = sn_labels

# Rows of the plot
imitAAs = [True, False]

# Set folder path
folder_title = "mutation_study"

mutations = utils.parse_float32_array(utils.getParameterValue("Plots/" + folder_title, "mutationChances"))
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


# Takes the result arrays edited from a results.txt and plots them in a grid (rows: imitation of AAs, columns: fraction of AAs)
def plot_mutation_coop_indexes(results: list, mutations: list, axisTitle: str, lineTitles: list, folder_path: str, line_colors: list):
    fig, axes = plt.subplots(len(results), len(results[0]), figsize=(24, 4 * len(results)), squeeze=False)

    for r in range(len(results)):
        for i in range(len(results[r])):
            # Create a single plot for each result
            ax = axes[r, i]
            res = results[r][i]

            for v in range(len(res)):
                # processResults gives a list of lines, more than one if the study was run several times
                for n, values in enumerate(res[v]):
                    bad = [round(float(x), 4) for x in values if x < 0 or x > 1]
                    if bad:
                        print(f"INVALID values (outside [0, 1]) for {lineTitles[v]}, A = {round(popsize * fractions[i])}: {bad}")
                    ax.plot(mutations, values, label=lineTitles[v] if n == 0 else None, color=line_colors[v], linewidth=2, marker="o", markersize=6, markeredgewidth=0)

            ax.axvline(1.0 / popsize, color="gray", linestyle="--", linewidth=1)  # the value used in the paper's code (1/Z)
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks(mutations)
            ax.set_xlim(min(mutations) / 1.5, max(mutations) * 1.5)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
            ax.set_ylim(0, 1)
            ax.tick_params(labelsize=10)
            ax.grid(alpha=0.3)
            if r == 0:
                ax.set_title("A = " + str(round(popsize * fractions[i])), fontsize=20)
            if r == len(results) - 1:
                ax.set_xticklabels([f"{m:g}" for m in mutations], fontsize=8, rotation=45)
                ax.set_xlabel(axisTitle, fontsize=20)
            else:
                ax.set_xticklabels([])
            if i == 0:
                ax.set_ylabel("Imit AAs = " + str(imitAAs[r]) + "\n" + r"Cooperation Index, $\mathit{I}$", fontsize=20)
            else:
                ax.set_yticklabels([])
            if r == 0 and i == len(results[r]) - 1:
                ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=10)

    fig.tight_layout()

    # Save the plot inside the folder
    plot_path = os.path.join(folder_path, "mutation_plot.png")
    fig.savefig(plot_path, dpi=300)


results = []
for imit in imitAAs:
    results_row = []
    for fraction in fractions:
        tags = [aa_strat + ":" + sn_label + "_" + str(round(popsize * fraction)) + "AAs" for sn_label in sn_labels]
        results_row.append(get_res_with_tag(tags, "_imit" + str(imit)))
    results.append(results_row)

colors = [(0.3686, 0.5059, 0.7098), (0.8784, 0.6118, 0.1412), (0.5608, 0.6902, 0.1961), (0.9216, 0.3843, 0.2078)]

plot_mutation_coop_indexes(results, mutations, axisTitle, lineTitles, folder_path, colors)
