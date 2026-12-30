import os
import time
from multiprocessing import Pool

import utils
from strategy_dynamics import coop_index, empty_all_caches

# Copy of cooperation_study.py, for several mutation chances (gamma) with and without imitation of AAs.
# The paper's code uses gamma = 1 / popsize = 0.01
# It is then necessary to run mutation_plots to generate the plots

foldername = "mutation_study"

popsize = 100  # Size of the population
pop_sample = 25  # Size of population for reputation dynamics

fixedAAreputations = False  # If true, AAs have fixed reputations
fixedAARep = "G"  # The fixed reputations the AAs have
imitAAs = [True, False]  # If true, adaptive agents can imitate AAs

errorAssign = 0.01  # Prob. of assigning the wrong reputation after an observation
errorExecut = 0.01  # Prob. of executing the wrong action
errorAssess = 0.01  # Prob. of incorrectly accessing the other's reputation before choosing an action

strengthOfSelection = 1.0
mutationChances = [0.001, 0.005, 0.01, 0.05, 0.1]  # mutation chances to try (the paper's code uses 0.01)

b = 2.0  # benefit of cooperation. c is always 1.0

# Fractions of AAs to be tested
fractions_AAs = [0.0, 0.04, 0.08, 0.12, 0.2, 0.4]
vectorNAAs = [round(popsize * f) for f in fractions_AAs]

# Strategies of AAs to test. Add to list to test more. Eg: ["AllC","Disc"] tests first AllC AAs, then Disc AAs
AA_pops_to_calc = ["Disc"]

# Social norms to test
norm_IS = utils.make_social_norm_error((1, 0, 1, 0), errorAssign)
norm_SS = utils.make_social_norm_error((1, 0, 1, 1), errorAssign)
norm_SH = utils.make_social_norm_error((1, 0, 0, 0), errorAssign)
norm_SJ = utils.make_social_norm_error((1, 0, 0, 1), errorAssign)
norms = [norm_IS, norm_SS, norm_SH, norm_SJ]

# Number of times each line is run. The reputation solver starts from a random vector, which makes Stern-Judging noisy
# in some settings, so it is run several times. Every run of a line starts with empty caches (see calc_point),
# so it is a new run of the solver. The plots show all the lines of a norm.
repeats = {"Stern-Judging": 3}

n_processes = 8 


def write_parameters(folder_path: str):
    parameters = {
        "Population Size": popsize,
        "fixedAAreputations": fixedAAreputations,
        "fixedAARep": fixedAARep,
        "Imit AAs": imitAAs,
        "errorAssign": errorAssign,
        "errorExecut": errorExecut,
        "errorAssess": errorAssess,
        "strengthOfSelection": strengthOfSelection,
        "mutationChances": mutationChances,
        "b": b,
        "Fractions": fractions_AAs,
        "Repeats": repeats,
        "Approximation Method": "Average Rep State with Downsampling",
        "Population Sample Size": pop_sample,
    }
    utils.write_parameters_txt(os.path.join(folder_path, "parameters.txt"), parameters)


# one point of the plot, runs in its own process
# (empty_all_caches() only at the first mutation chance of a line, see the chunksize below: the reputations do not depend
# on gamma so they are calculated once for the whole line, but every repeat of a line starts from empty caches)
def calc_point(label: str, norm: tuple, nAAs: int, index_AA: int, canImitateAAs: bool, mutationChance: float) -> float:
    print(f"Running sn={label} nAAs={nAAs} index={index_AA} imit={canImitateAAs} gamma={mutationChance}")
    if mutationChance == mutationChances[0]:
        empty_all_caches()
    value = coop_index(norm, nAAs, index_AA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, strengthOfSelection)
    return value


def plot_mutation_study():
    folder_path = utils.make_plot_folder(foldername)

    write_parameters(folder_path)

    labels = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging"]

    for AAsPop in AA_pops_to_calc:
        index_AA = 0 if AAsPop == "AllC" else (1 if AAsPop == "AllD" else 2)

        with Pool(n_processes) as pool:
            for norm, label in zip(norms, labels):
                lines = []
                for nAAs in vectorNAAs:
                    for canImitateAAs in imitAAs:
                        for repeat in range(repeats.get(label, 1)):
                            lines.append((nAAs, canImitateAAs))
                points = [(label, norm, nAAs, index_AA, canImitateAAs, gamma) for nAAs, canImitateAAs in lines for gamma in mutationChances]
                # one line per process, so the reputations are only calculated once for all values of gamma
                values_for_norm = pool.starmap(calc_point, points, chunksize=len(mutationChances))

                for i, (nAAs, canImitateAAs) in enumerate(lines):
                    utils.write_result_txt(os.path.join(folder_path, "results.txt"), AAsPop + ":" + label + "_" + str(nAAs) + "AAs_imit" + str(canImitateAAs), values_for_norm[i * len(mutationChances):(i + 1) * len(mutationChances)])


if __name__ == "__main__":
    start = time.time()
    plot_mutation_study()
    print(f"{time.time() - start:.1f} seconds")
