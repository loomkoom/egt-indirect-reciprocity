import os
import time
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np

import utils
from strategy_dynamics import coop_index, empty_all_caches

foldername = "example_coop_study"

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

b = 2.0  # benefit of cooperation. c is always 1.0

# Fractions of AAs to be tested
fractions_AAs = [0.0] + [i / pop_sample for i in range(1, pop_sample)]
vectorNAAs = [round(popsize * f) for f in fractions_AAs]

# Strategies of AAs to test. Add to list to test more. Eg: ["AllC","Disc"] tests first AllC AAs, then Disc AAs
AA_pops_to_calc = ["Disc"]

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
        "fixedAAreputations": fixedAAreputations,
        "fixedAARep": fixedAARep,
        "Imit AAs": canImitateAAs,
        "errorAssign": errorAssign,
        "errorExecut": errorExecut,
        "errorAssess": errorAssess,
        "strengthOfSelection": strengthOfSelection,
        "mutationChance": mutationChance,
        "b": b,
        "Fractions": fractions_AAs,
        "Approximation Method": "Average Rep State with Downsampling",
        "Population Sample Size": pop_sample,
    }
    utils.write_parameters_txt(os.path.join(folder_path, "parameters.txt"), parameters)


# one point of the plot, runs in its own process
def calc_point(label: str, norm: tuple, nAAs: int, index_AA: int) -> float:
    print(f"Running sn={label} nAAs={nAAs} index={index_AA}")
    value = coop_index(norm, nAAs, index_AA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, strengthOfSelection)
    empty_all_caches()
    return value


def plot_coop_index():
    folder_path = utils.make_plot_folder(foldername)

    write_parameters(folder_path)

    line_colors = [(0.3686, 0.5059, 0.7098), (0.8784, 0.6118, 0.1412), (0.5608, 0.6902, 0.1961), (0.9216, 0.3843, 0.2078), (0.5, 0.5, 0.5)]
    labels = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging", "All Good"]

    for AAsPop in AA_pops_to_calc:
        index_AA = 0 if AAsPop == "AllC" else (1 if AAsPop == "AllD" else 2)

        # Create a single plot for each AAsPop
        fig, ax = plt.subplots(figsize=(8, 5))

        with Pool(n_processes) as pool:
            for norm, color, label in zip(norms, line_colors, labels):
                points = [(label, norm, nAAs, index_AA) for nAAs in vectorNAAs]
                values_for_norm = pool.starmap(calc_point, points, chunksize=1)

                # Add lines incrementally for each norm
                ax.plot(fractions_AAs, values_for_norm, label=label, color=color, linewidth=1.2)

                utils.write_result_txt(os.path.join(folder_path, "results.txt"), AAsPop + ":" + label, values_for_norm)

        ax.set_xlabel(f"Fraction of {AAsPop} AAs")
        ax.set_ylabel("Cooperation Index")
        ax.set_title(f"Cooperation Index for {AAsPop}")
        ax.set_xticks(np.arange(0, max(fractions_AAs), 0.1))
        ax.set_yticks(np.arange(0, 1.01, 0.1))
        ax.set_xlim(0, max(fractions_AAs))
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        fig.tight_layout()

        # Save the plot inside the folder
        plot_path = os.path.join(folder_path, f"#{AAsPop}_coop_index.png")
        fig.savefig(plot_path, dpi=1000)


if __name__ == "__main__":
    start = time.time()
    plot_coop_index()
    print(f"{time.time() - start:.1f} seconds")
