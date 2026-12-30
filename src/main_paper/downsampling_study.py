import os
import time
from multiprocessing import Pool

import utils
from strategy_dynamics import coop_index, empty_all_caches

# Copy of cooperation_study.py, for several sizes of the reduced population used for the reputation dynamics (pop_sample, Z').
# The paper uses pop_sample = 25. Z' = 50 is about 25 times slower than Z' = 25.
# It is then necessary to run downsampling_plots to generate the plots

foldername = "downsampling_study"

popsize = 100  # Size of the population

fixedAAreputations = False  # If true, AAs have fixed reputations
fixedAARep = "G"  # The fixed reputations the AAs have
imitAAs = [True]  # If true, adaptive agents can imitate AAs (add False to also run without imitation)

errorAssign = 0.01  # Prob. of assigning the wrong reputation after an observation
errorExecut = 0.01  # Prob. of executing the wrong action
errorAssess = 0.01  # Prob. of incorrectly accessing the other's reputation before choosing an action

strengthOfSelection = 1.0
mutationChance = 1.0 / popsize

b = 2.0  # benefit of cooperation. c is always 1.0

# Sizes of the reduced population to try (the paper's code uses 25).
# The number of AAs in the reduced population is round(A * Z' / Z): it is only exact when this is a whole number,
# for A = 4 that is Z' = 25, 50, 75, 100. With Z' = 10 and A = 4 there are no AAs left in the reduced population.
pop_samples = [10, 25, 40, 50]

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
labels = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging"]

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
        "mutationChance": mutationChance,
        "b": b,
        "Fractions": fractions_AAs,
        "Approximation Method": "Average Rep State with Downsampling",
        "Population Sample Sizes": pop_samples,
    }
    utils.write_parameters_txt(os.path.join(folder_path, "parameters.txt"), parameters)


# one point of the plot, runs in its own process
# (the caches are emptied, the reputations depend on pop_sample so nothing can be reused between points)
def calc_point(label: str, norm: tuple, nAAs: int, index_AA: int, canImitateAAs: bool, pop_sample: int) -> float:
    print(f"Running sn={label} nAAs={nAAs} index={index_AA} imit={canImitateAAs} pop_sample={pop_sample}")
    value = coop_index(norm, nAAs, index_AA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, strengthOfSelection)
    empty_all_caches()
    return value


def plot_downsampling_study():
    folder_path = utils.make_plot_folder(foldername)

    write_parameters(folder_path)

    for AAsPop in AA_pops_to_calc:
        index_AA = 0 if AAsPop == "AllC" else (1 if AAsPop == "AllD" else 2)

        lines = [(label, norm, nAAs, canImitateAAs) for norm, label in zip(norms, labels) for nAAs in vectorNAAs for canImitateAAs in imitAAs]
        points = [(label, norm, nAAs, index_AA, canImitateAAs, pop_sample) for label, norm, nAAs, canImitateAAs in lines for pop_sample in pop_samples]

        with Pool(n_processes) as pool:
            # chunksize=1 because the points are very different in duration (Z' = 50 is much slower than Z' = 10)
            values = pool.starmap(calc_point, points, chunksize=1)

        # written here, not in the processes, so two processes never write to results.txt at the same time
        for i, (label, norm, nAAs, canImitateAAs) in enumerate(lines):
            utils.write_result_txt(os.path.join(folder_path, "results.txt"), AAsPop + ":" + label + "_" + str(nAAs) + "AAs_imit" + str(canImitateAAs), values[i * len(pop_samples):(i + 1) * len(pop_samples)])


if __name__ == "__main__":
    start = time.time()
    plot_downsampling_study()
    print(f"{time.time() - start:.1f} seconds")
