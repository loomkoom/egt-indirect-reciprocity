import os
import time
from multiprocessing import Pool

import utils
from strategy_dynamics import coop_index, empty_all_caches

# Copy of cooperation_study.py, for social norms in between the four main ones: (1, 0, x, y), where
# x is the chance of being Good after helping a Bad, and y the chance of being Good after refusing a Bad.
# Shunning = (1, 0, 0, 0), Image Score = (1, 0, 1, 0), Stern-Judging = (1, 0, 0, 1), Simple-Standing = (1, 0, 1, 1)
# It is then necessary to run norm_plots to generate the plots

foldername = "norm_study"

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
fractions_AAs = [0.0, 0.04]
vectorNAAs = [round(popsize * f) for f in fractions_AAs]

# Strategies of AAs to test. Add to list to test more. Eg: ["AllC","Disc"] tests first AllC AAs, then Disc AAs
AA_pops_to_calc = ["Disc"]

# values to try for x and y in the social norm (1, 0, x, y)
norm_values = [0.0, 0.25, 0.5, 0.75, 1.0]

# Social norms to test
norms = []
labels = []
for x in norm_values:
    for y in norm_values:
        norms.append(utils.make_social_norm_error((1, 0, x, y), errorAssign))
        labels.append("(1, 0, " + str(x) + ", " + str(y) + ")")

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
        "Norm values": norm_values,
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


def plot_norm_study():
    folder_path = utils.make_plot_folder(foldername)

    write_parameters(folder_path)

    for AAsPop in AA_pops_to_calc:
        index_AA = 0 if AAsPop == "AllC" else (1 if AAsPop == "AllD" else 2)

        with Pool(n_processes) as pool:
            for norm, label in zip(norms, labels):
                points = [(label, norm, nAAs, index_AA) for nAAs in vectorNAAs]
                values_for_norm = pool.starmap(calc_point, points, chunksize=1)

                utils.write_result_txt(os.path.join(folder_path, "results.txt"), AAsPop + ":" + label, values_for_norm)


if __name__ == "__main__":
    start = time.time()
    plot_norm_study()
    print(f"{time.time() - start:.1f} seconds")
