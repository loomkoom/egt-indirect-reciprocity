import os
import time
from multiprocessing import Pool

import utils
# CHANGED: the cooperation index and the two norms come from the different norms versions of the strategy and reputation files
from strategy_dynamics_diff_norms import coop_index, empty_all_caches
from reputation_dynamics_diff_norms import two_norms

# Copy of norm_study.py, for AAs that are judged by a different social norm than the humans.
# It is then necessary to run diff_norm_plots to generate the plots

# CHANGED: new folder name, so the results of norm_study are not touched
foldername = "diff_norm_study"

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
# CHANGED: 0.08 added (A = 8) (cause with 0 AAs the norm of the AAs doesn't matter, so that column is the paper's result for that human norm)
fractions_AAs = [0.0, 0.04, 0.08]
vectorNAAs = [round(popsize * f) for f in fractions_AAs]

# Strategies of AAs to test. Add to list to test more. Eg: ["AllC","Disc"] tests first AllC AAs, then Disc AAs
AA_pops_to_calc = ["Disc"]

# CHANGED: replaced the values of x and y by the names and the norms for the humans and for the AAs
human_norm_names = ["IS", "SS", "SH", "SJ"]
AA_norm_names = ["IS", "SS", "SH", "SJ", "AG", "AB"]
named_norms = {"IS": (1, 0, 1, 0), "SS": (1, 0, 1, 1), "SH": (1, 0, 0, 0), "SJ": (1, 0, 0, 1), "AG": (1, 1, 1, 1), "AB": (0, 0, 0, 0)}

# CHANGED: norms to test: all pairs (human norm, AA norm), as one tuple of 8 numbers
norms = []
labels = []
for human_name in human_norm_names:
    for AA_name in AA_norm_names:
        norms.append(two_norms(utils.make_social_norm_error(named_norms[human_name], errorAssign),
                               utils.make_social_norm_error(named_norms[AA_name], errorAssign)))
        labels.append("humans=" + human_name + ", AAs=" + AA_name)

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
        # CHANGED: the names of the norms instead of the values of x and y, written as text so diff_norm_plots can read them
        "Human norms": ", ".join(human_norm_names),
        "AA norms": ", ".join(AA_norm_names),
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