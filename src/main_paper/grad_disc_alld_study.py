import os
import time

import matplotlib.pyplot as plt
import numpy as np

import utils
from strategy_dynamics import empty_all_caches, grad_disc_alld

foldername = "example_grad_study"

popsize = 100  # Size of the population
pop_sample = 25  # Size of population for reputation dynamics

fixedAAreputations = False  # If true, AAs have fixed reputations
fixedAARep = "G"  # The fixed reputations the AAs have
canImitateAAs = False  # If true, adaptive agents can imitate AAs

errorAssign = 0.01  # Prob. of assigning the wrong reputation after an observation
errorExecut = 0.01  # Prob. of executing the wrong action
errorAssess = 0.01  # Prob. of incorrectly accessing the other's reputation before choosing an action

strengthOfSelection = 1.0
mutationChance = 1.0 / popsize

b = 2.0  # benefit of cooperation. c is always 1.0

# Fractions of AAs to be tested
fractions_AAs = [0.0, 1 / pop_sample, 2 / pop_sample, 3 / pop_sample]
vectorNAAs = [round(popsize * f) for f in fractions_AAs]

# Strategies of AAs to test. Add to list to test more. Eg: ["AllC","Disc"] tests first AllC AAs, then Disc AAs
AA_pops_to_calc = ["Disc"]

# Social norms to test
norm_IS = utils.make_social_norm_error((1, 0, 1, 0), errorAssign)
norm_SS = utils.make_social_norm_error((1, 0, 1, 1), errorAssign)
norm_SH = utils.make_social_norm_error((1, 0, 0, 0), errorAssign)
norm_SJ = utils.make_social_norm_error((1, 0, 0, 1), errorAssign)
norms = [norm_IS, norm_SS, norm_SH, norm_SJ]


def write_parameters(folder_path: str):
    parameters = {
        "Population Size": popsize,
        "fixedAAreputations": fixedAAreputations,
        "fixedAARep": fixedAARep,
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


def plot_grad_study():
    folder_path = utils.make_plot_folder(foldername)

    write_parameters(folder_path)

    line_colors = [(0.3686, 0.5059, 0.7098), (0.8784, 0.6118, 0.1412), (0.5608, 0.6902, 0.1961), (0.9216, 0.3843, 0.2078)]
    norm_names = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging"]

    for AAsPop in AA_pops_to_calc:
        index_AA = 0 if AAsPop == "AllC" else (1 if AAsPop == "AllD" else 2)

        fig, axes = plt.subplots(1, 4, figsize=(18, 4))

        maxRes = -np.inf
        minRes = np.inf
        for i in range(len(norms)):
            ax = axes[i]

            # create each line and add it to the plot
            for nAAs in vectorNAAs:
                alpha = 1 - (nAAs * 6.5) / popsize

                rr = range(0, popsize - nAAs + 1, popsize // pop_sample)
                results = [grad_disc_alld(0, nAllD, norms[i], nAAs, index_AA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, strengthOfSelection) for nAllD in rr]

                maxRes, minRes = max(max(results), maxRes), min(min(results), minRes)

                rrFrac = [k / popsize for k in rr]
                ax.plot(rrFrac, results, color=line_colors[i], linewidth=2, alpha=alpha)

                # Check for intersections with x-axis
                for t in range(len(results) - 1):
                    if np.sign(results[t]) * np.sign(results[t + 1]) < 0:
                        # Interpolate to find the precise intersection point
                        m = (results[t + 1] - results[t]) / (rrFrac[t + 1] - rrFrac[t])
                        c = results[t] - m * rrFrac[t]
                        x_intersection = -c / m
                        ax.plot(x_intersection, 0, "o", color=line_colors[i], alpha=alpha, markersize=8, markeredgewidth=0)

            # plot a black line at 0
            ax.axhline(0, color="black", linewidth=1.5)

        # last plot has fake lines to put label in gray
        for nAAs in vectorNAAs:
            axes[3].plot([0, 1], [-1000, -1000], label=f"A = {nAAs}", color=(0.5, 0.5, 0.5), linewidth=2, alpha=1 - (nAAs * 6.5) / popsize)
        axes[3].legend(loc="lower left", fontsize=10)

        for i in range(len(norms)):
            axes[i].set_title(norm_names[i], fontsize=20)
            axes[i].set_xlabel("Fraction of Disc", fontsize=20)
            axes[i].set_xticks(np.arange(0, 1.01, 0.1))
            axes[i].set_yticks(np.arange(-1, 1.001, 0.01))
            axes[i].set_xlim(0, 1.02)
            axes[i].set_ylim(minRes - 0.02, maxRes + 0.02)
            axes[i].tick_params(labelsize=10)
            axes[i].grid(alpha=0.3)
        axes[0].set_ylabel("Gradient of Selection", fontsize=20)
        fig.tight_layout()

        # Save the plot inside the folder
        plot_path = os.path.join(folder_path, "grad_sel_alld_disc.png")
        fig.savefig(plot_path, dpi=1000)

        empty_all_caches()


if __name__ == "__main__":
    start = time.time()
    plot_grad_study()
    print(f"{time.time() - start:.1f} seconds")
