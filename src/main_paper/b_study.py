import os
import time
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np

import utils
from strategy_dynamics import coop_index, empty_all_caches

foldername = "example_b_study"

popsize = 100  # Size of the population
pop_sample = 25  # Size of population for reputation dynamics

fixedAAreputations = False  # If true, AAs have fixed reputations
fixedAARep = "G"  # The fixed reputations the AAs have
canImitateAAs = True  # If true, adaptive agents can imitate AAs

errorAssign = 0.01  # Prob. of assigning the wrong reputation after an observation
errorExecut = 0.01  # Prob. of executing the wrong action
errorAssess = 0.01  # Prob. of incorrectly accessing the other's reputation before choosing an action

strengthOfSelection = 1.0
mutationChance = 1.0 / popsize

bs = [1 + 0.25 * i for i in range(29)]  # benefit of cooperation values to try (1 to 8). c is always 1.0

# Social norms to test
norm_IS = utils.make_social_norm_error((1, 0, 1, 0), errorAssign)
norm_SS = utils.make_social_norm_error((1, 0, 1, 1), errorAssign)
norm_SH = utils.make_social_norm_error((1, 0, 0, 0), errorAssign)
norm_SJ = utils.make_social_norm_error((1, 0, 0, 1), errorAssign)
norm_AG = utils.make_social_norm_error((1, 1, 1, 1), errorAssign)
norms = [norm_IS, norm_SS, norm_SH, norm_SJ, norm_AG]

n_processes = 8  # the julia code uses threads here


def write_parameters(folder_path: str):
    parameters = {
        "Population Size": popsize,
        "Type": "Studying coop for different bs",
        "errorAssign": errorAssign,
        "errorExecut": errorExecut,
        "errorAssess": errorAssess,
        "strengthOfSelection": strengthOfSelection,
        "mutationChance": mutationChance,
        "Approximation Method": "Average Rep State with Downsampling",
        "Population Sample Size": pop_sample,
    }
    utils.write_parameters_txt(os.path.join(folder_path, "parameters.txt"), parameters)


# one point of the plot, runs in its own process
def calc_point(label: str, norm: tuple, b: float) -> float:
    print(f"running args sn={label} b={b}")
    # no AAs here, so the index of the AA strategy does not matter
    value = coop_index(norm, 0, 0, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, strengthOfSelection)
    empty_all_caches()
    return value


def plot_b_study():
    folder_path = utils.make_plot_folder(foldername)

    write_parameters(folder_path)

    line_colors = [(0.3686, 0.5059, 0.7098), (0.8784, 0.6118, 0.1412), (0.5608, 0.6902, 0.1961), (0.9216, 0.3843, 0.2078), (0.5, 0.5, 0.5)]
    markerTypes = ["o", "s", "v", "^", "D"]
    labels = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging", "All Good"]

    fig, ax = plt.subplots(figsize=(8, 5))

    with Pool(n_processes) as pool:
        for norm, color, label, markerType in zip(norms, line_colors, labels, markerTypes):
            points = [(label, norm, b) for b in bs]
            values_for_norm = pool.starmap(calc_point, points, chunksize=1)

            # Add lines incrementally for each norm
            ax.plot(bs, values_for_norm, label=label, color=color, linewidth=2, marker=markerType, markersize=6, markeredgewidth=0)

            utils.write_result_txt(os.path.join(folder_path, "results.txt"), label, values_for_norm)

    ax.set_xlabel("Donation benefit, b", fontsize=20)
    ax.set_ylabel(r"Cooperation Index, $\mathit{I}$", fontsize=20)
    ax.set_xticks(range(1, 9))
    ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.set_xlim(1, max(bs) + 0.01)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=12)
    fig.tight_layout()

    # Save the plot inside the folder
    plot_path = os.path.join(folder_path, "b_study.png")
    fig.savefig(plot_path, dpi=1000)


if __name__ == "__main__":
    start = time.time()
    plot_b_study()
    print(f"{time.time() - start:.1f} seconds")
