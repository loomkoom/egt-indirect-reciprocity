import os
import time
from multiprocessing import Pool

import utils
from mixed_dynamics import coop_index_mixed, empty_all_caches_mixed

# Copy of cooperation_study.py, with good (Disc) and bad (AllD) AAs in the population at the same time.
# It is then necessary to run mixed_plots to generate the plots

foldername = "mixed_study"

popsize = 100  # Size of the population
pop_sample = 25  # Size of population for reputation dynamics

imitAAs = [True, False]  # If true, adaptive agents can imitate AAs

errorAssign = 0.01  # Prob. of assigning the wrong reputation after an observation
errorExecut = 0.01  # Prob. of executing the wrong action
errorAssess = 0.01  # Prob. of incorrectly accessing the other's reputation before choosing an action

strengthOfSelection = 1.0
mutationChance = 1.0 / popsize

b = 2.0  # benefit of cooperation. c is always 1.0

# Numbers of good (Disc) and bad (AllD) AAs to be tested
nGoodAAs = [0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64]
nBadAAs = [0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40]
maxAAs = 96  # at most 96 AAs in total, as in cooperation_study (64 + 40 is skipped)

# Social norms to test
norm_IS = utils.make_social_norm_error((1, 0, 1, 0), errorAssign)
norm_SS = utils.make_social_norm_error((1, 0, 1, 1), errorAssign)
norm_SH = utils.make_social_norm_error((1, 0, 0, 0), errorAssign)
norm_SJ = utils.make_social_norm_error((1, 0, 0, 1), errorAssign)
norm_AG = utils.make_social_norm_error((1, 1, 1, 1), errorAssign)
norms = [norm_IS, norm_SS, norm_SH, norm_SJ, norm_AG]
labels = ["Image Score", "Simple-Standing", "Shunning", "Stern-Judging", "All Good"]

n_processes = 8  # the julia code uses threads here


def write_parameters(folder_path: str):
    parameters = {
        "Population Size": popsize,
        "Imit AAs": imitAAs,
        "errorAssign": errorAssign,
        "errorExecut": errorExecut,
        "errorAssess": errorAssess,
        "strengthOfSelection": strengthOfSelection,
        "mutationChance": mutationChance,
        "b": b,
        "Good AAs": nGoodAAs,
        "Bad AAs": nBadAAs,
        "Approximation Method": "Average Rep State with Downsampling",
        "Population Sample Size": pop_sample,
    }
    utils.write_parameters_txt(os.path.join(folder_path, "parameters.txt"), parameters)


# one point of the plot, runs in its own process
def calc_point(label: str, norm: tuple, nGood: int, nBad: int, canImitateAAs: bool) -> float:
    # too many AAs in total: no value, this cell stays empty in the plot
    if nGood + nBad > maxAAs:
        return float("nan")
    print(f"Running sn={label} good={nGood} bad={nBad} imit={canImitateAAs}")
    value = coop_index_mixed(norm, (0, nBad, nGood), errorAssess, errorExecut, popsize, pop_sample, canImitateAAs, b, mutationChance, strengthOfSelection)
    empty_all_caches_mixed()
    return value


def plot_mixed_study():
    folder_path = utils.make_plot_folder(foldername)

    write_parameters(folder_path)

    with Pool(n_processes) as pool:
        for norm, label in zip(norms, labels):
            lines = []
            for canImitateAAs in imitAAs:
                for nBad in nBadAAs:
                    lines.append((canImitateAAs, nBad))

            points = []
            for canImitateAAs, nBad in lines:
                for nGood in nGoodAAs:
                    points.append((label, norm, nGood, nBad, canImitateAAs))
            values_for_norm = pool.starmap(calc_point, points, chunksize=1)

            for i, (canImitateAAs, nBad) in enumerate(lines):
                utils.write_result_txt(os.path.join(folder_path, "results.txt"), "Mixed:" + label + "_imit" + str(canImitateAAs) + "_" + str(nBad) + "BadAAs", values_for_norm[i * len(nGoodAAs):(i + 1) * len(nGoodAAs)])


if __name__ == "__main__":
    start = time.time()
    plot_mixed_study()
    print(f"{time.time() - start:.1f} seconds")
