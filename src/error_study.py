import os
import time
from multiprocessing import Pool

import utils
from strategy_dynamics import coop_index, empty_all_caches

# Code used to generate cooperation results for a single type of AA (eg: Disc) under a single social norm, but varying one of the 3 errors.
# We run the code for no AAs, some AAs with dynamic rep, and some G AAs.
# It is then necessary to run error_plots to generate the plots

foldername = "example_error_study"

popsize = 100  # Size of the population
pop_sample = 25  # Size of population for reputation dynamics

fixedAARep = "G"  # The fixed reputations the AAs have
canImitateAAs = True  # If true, adaptive agents can imitate AAs

errorAssign = 0.01  # Prob. of assigning the wrong reputation after an observation
errorExecut = 0.01  # Prob. of executing the wrong action
errorAssess = 0.01  # Prob. of incorrectly accessing the other's reputation before choosing an action

strengthOfSelection = 1.0
mutationChance = 1.0 / popsize

# Fractions of AAs to be tested
fracAAs = 2.0 / 25.0

# Donation game parameters
b = 2.0  # benefit
c = 1  # cost of cooperation

fraction_errors = utils.generate_log_spaced_values(0.0, 0.5, 40)

# Strategy of AAs to test. Pick between AllC, AllD or Disc
AAsPop = "Disc"

# Social norms to test
norm_IS_noerror = (1, 0, 1, 0)
norm_SS_noerror = (1, 0, 1, 1)
norm_SH_noerror = (1, 0, 0, 0)
norm_SJ_noerror = (1, 0, 0, 1)
all_norms = [norm_IS_noerror, norm_SS_noerror, norm_SH_noerror, norm_SJ_noerror]
norm_labels = ["IS", "SS", "SH", "SJ"]

norm_to_study = norm_IS_noerror

fixedAAreputations = False

n_processes = 8  # the julia code runs this study one point at a time, that takes hours here


def write_parameters(folder_path: str):
    parameters = {
        "Error Study": " ",
        "Population Size": popsize,
        "strengthOfSelection": strengthOfSelection,
        "mutationChance": mutationChance,
        "b": b,
        "Error Fractions": fraction_errors,
        "Approximation Method": "Average Rep State with Downsampling",
        "Population Sample Size": pop_sample,
    }
    utils.write_parameters_txt(os.path.join(folder_path, "parameters.txt"), parameters)


# one point of the plot, runs in its own process
def calc_point(message: str, *coop_index_args) -> float:
    print(message)
    value = coop_index(*coop_index_args)
    empty_all_caches()
    return value


def calculateErrors(norm_label: str, labelAAType: str, nAAs: int, index_AA: int, folder_path: str, pool):
    results_path = os.path.join(folder_path, "results.txt")

    for errorType in range(3):
        points = []
        # First, calculate exec error
        if errorType == 0:
            for error in fraction_errors:
                message = f"running error calc SN={norm_label} AAs={labelAAType} errorType=ExecError errorVal={error}"
                points.append((message, norm_to_study, nAAs, index_AA, errorAssess, error, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, strengthOfSelection))
            result_for_error = pool.starmap(calc_point, points, chunksize=1)
            utils.write_result_txt(results_path, AAsPop + ":" + norm_label + "_" + labelAAType + "ExecError", result_for_error)

        # Then, calculate assign error
        elif errorType == 1:
            for error in fraction_errors:
                message = f"running error calc SN={norm_label} AAs={labelAAType} errorType=AssignError errorVal={error}"
                normWithError = utils.make_social_norm_error(norm_to_study, error)
                points.append((message, normWithError, nAAs, index_AA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, strengthOfSelection))
            result_for_error = pool.starmap(calc_point, points, chunksize=1)
            utils.write_result_txt(results_path, AAsPop + ":" + norm_label + "_" + labelAAType + "AssignError", result_for_error)

        # Finally, calculate assess error
        else:
            for error in fraction_errors:
                message = f"running error calc SN={norm_label} AAs={labelAAType} errorType=AssessError errorVal={error}"
                points.append((message, norm_to_study, nAAs, index_AA, error, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, strengthOfSelection))
            result_for_error = pool.starmap(calc_point, points, chunksize=1)
            utils.write_result_txt(results_path, AAsPop + ":" + norm_label + "_" + labelAAType + "AssessError", result_for_error)


def plot_error_study():
    global norm_to_study

    folder_path = utils.make_plot_folder(foldername)

    write_parameters(folder_path)

    index_AA = 0 if AAsPop == "AllC" else (1 if AAsPop == "AllD" else 2)

    with Pool(n_processes) as pool:
        for n in range(len(all_norms)):
            norm_to_study = all_norms[n]
            norm_label = norm_labels[n]
            for i in range(3):
                nAAs = 0
                # same as in the julia code: this is a local variable, calculateErrors still uses the
                # fixedAAreputations = False from the top of the file, also for the FRAAs
                fixedAAreputations = False

                # First, calculate for no AAs
                if i == 0:
                    labelAAType = "NoAAs"
                # Then, calculate for x% dynamic-rep AAs
                elif i == 1:
                    nAAs = round(popsize * fracAAs)
                    labelAAType = "AAs"
                # Finally, calculate for x% FRAAs
                else:
                    nAAs = round(popsize * fracAAs)
                    fixedAAreputations = True
                    labelAAType = "FRAAs"
                calculateErrors(norm_label, labelAAType, nAAs, index_AA, folder_path, pool)


if __name__ == "__main__":
    start = time.time()
    plot_error_study()
    print(f"{time.time() - start:.1f} seconds")
