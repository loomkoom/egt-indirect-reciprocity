import ast
import os
import pickle
import re
import warnings
from datetime import datetime

import numpy as np
from egttools.utils import calculate_stationary_distribution

# egttools warns when the system is almost singular and then switches to its ARPACK solver
warnings.filterwarnings("ignore", message="The linear system for the stationary distribution is singular")

# --------------------------
# Strat labels
# --------------------------

STRAT_ALLC = 0
STRAT_ALLD = 1
STRAT_DISC = 2

# --------------------------
# Default norms
# --------------------------

# common social norms
# tuples instead of lists, because lru_cache can't store lists
snIS_noerrors = (1.0, 0.0, 1.0, 0.0)
snSJ_noerrors = (1.0, 0.0, 0.0, 1.0)
snSH_noerrors = (1.0, 0.0, 0.0, 0.0)
snSS_noerrors = (1.0, 0.0, 1.0, 1.0)
snAG = (1.0, 1.0, 1.0, 1.0)
snAB = (0.0, 0.0, 0.0, 0.0)


# --------------------------
# Memoization
# --------------------------

def clear_memoization_list(functions: list):
    for f in functions:
        f.cache_clear()


# --------------------------
# Plot folder making and parameter and results input
# --------------------------

def make_plot_folder(foldername: str = "") -> str:
    # get current date and hour
    current_date_hour = datetime.now()

    # create a formatted string for the folder name
    folder_name = current_date_hour.strftime("#%Y#%m#%d_#%H#%M") if foldername == "" else foldername

    # create the folder if it doesn't exist
    folder_path = os.path.join("Plots", folder_name)
    os.makedirs(folder_path, exist_ok=True)

    return folder_path


def write_parameters(folder_path: str, sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, assessError: float, b: float, mutChance: float, gossipRounds: int, strengthOfSelection: float, parameterVaried: str, rangeOfValues: list, imitAAs: bool):
    parameters = {
        "Population Size": popsize,
        "Frac. Interaction AA": interactionsAA,
        "Strat AA": stratAA,
        "Imit AAs": imitAAs,
        "snH_H_H": sns[0],
        "snH_AA_H": sns[1],
        "snH_H_AA": sns[2],
        "snAA_H_H": sns[3],
        "snAA_H_AA": sns[4],
        "errorExecut": execError,
        "errorAssess": assessError,
        "strengthOfSel": strengthOfSelection,
        "mutationChance": mutChance,
        "b/c": b,
        "Gossip Rounds": gossipRounds,
        "----------": "",
        "Parameter Varied": parameterVaried,
        "Range of Values": rangeOfValues,
    }
    write_parameters_txt(os.path.join(folder_path, "parameters.txt"), parameters)


def write_parameters_txt(path: str, parameters: dict):
    try:
        with open(path, "w") as file:
            for param, value in parameters.items():
                print(f"{param} = {value}", file=file)
        print(f"Parameters written to {path}\n")
    except OSError as e:
        print(f"Error writing parameters: {e}\n")


# writes any result in the format A -> B in a file
def write_result_txt(path: str, tag: str, result: list):
    try:
        with open(path, "a") as file:
            print(f"{tag} -> {result}", file=file)
    except OSError as e:
        print(f"Error writing data: {e}\n")


# write all results straight from a list of strategy.get_all_data() to the respective files
# the txt files are appended to, since this is called each time the results are calculated
def write_all_results(path: str, tag: str, allResults: list, save_txt: bool = False):
    # create the path for the folder and create the folder if it doesn't exist
    resultsPath = os.path.join(path, "Results")

    # save the results list with pickle (the julia code uses serialize)
    savedVarPath = os.path.join(resultsPath, "ResultsBackup")
    os.makedirs(savedVarPath, exist_ok=True)
    with open(os.path.join(savedVarPath, tag + "_results.pkl"), "wb") as fileBackup:
        pickle.dump(allResults, fileBackup)

    if save_txt:
        # go over each of the vars to make txts with all data
        valuesPath = os.path.join(resultsPath, "CoopIndex")
        os.makedirs(valuesPath, exist_ok=True)
        val = [data[0][0].tolist() for data in allResults]
        write_result_txt(os.path.join(valuesPath, "CoopIndex_Avg.txt"), tag, val)
        val = [data[0][1] for data in allResults]
        write_result_txt(os.path.join(valuesPath, "CoopIndex_All.txt"), tag, val)

        valuesPath = os.path.join(resultsPath, "Reputation")
        os.makedirs(valuesPath, exist_ok=True)
        val = [data[1][0].tolist() for data in allResults]
        write_result_txt(os.path.join(valuesPath, "Reputation_Avg.txt"), tag, val)
        val = [data[1][1] for data in allResults]
        write_result_txt(os.path.join(valuesPath, "Reputation_All.txt"), tag, val)

        valuesPath = os.path.join(resultsPath, "StatDist")
        os.makedirs(valuesPath, exist_ok=True)
        val = [data[2].tolist() for data in allResults]
        write_result_txt(os.path.join(valuesPath, "StatDist.txt"), tag, val)
        val = [data[3] for data in allResults]
        write_result_txt(os.path.join(valuesPath, "State_Avg.txt"), tag, val)

        valuesPath = os.path.join(resultsPath, "Agreement")
        os.makedirs(valuesPath, exist_ok=True)
        val = [data[4][0].tolist() for data in allResults]
        write_result_txt(os.path.join(valuesPath, "Agreement_Avg.txt"), tag, val)
        val = [data[4][1] for data in allResults]
        write_result_txt(os.path.join(valuesPath, "Agreement_All.txt"), tag, val)

        valuesPath = os.path.join(resultsPath, "GradientOfSelection")
        os.makedirs(valuesPath, exist_ok=True)
        val = [data[5] for data in allResults]
        write_result_txt(os.path.join(valuesPath, "Gradients.txt"), tag, val)


def read_parameters(file_path: str) -> dict:
    params = {}
    with open(file_path) as file:
        for line in file:
            parts = line.split("=")
            key = parts[0].strip()
            try:
                value = float(parts[1])
            except ValueError:
                value = [float(x) for x in parts[1].split(",")]
            params[key] = value
    return params


# --------------------------
# Result extraction from txt
# --------------------------

# converts a coopIndex.txt to a list of lists with the cooperation index of each
def process_results(filepath: str, population: str) -> list:
    result_arrays = []
    with open(filepath) as file:
        for line in file:
            if line.startswith(population):
                # extract the array part from the line
                array_part = line.split(" -> ")[1]
                # remove the brackets, and "Float64" if the file was written by the julia code
                array_string = re.sub(r"Float64|\[|\]", "", array_part)
                # convert the comma-separated string into a list of floats
                result_arrays.append([float(x) for x in array_string.split(",")])
    return result_arrays


# only open files that you made yourself, pickle can run code from the file
def deserialize_file(file_path: str) -> list:
    with open(file_path, "rb") as file:
        data = pickle.load(file)
    return data


# --------------------------
# Processing results
# --------------------------

def get_average_rep_states(results: tuple, popsize: int) -> list:
    # receives the result straight from get_all_data
    # returns the average human reputation for each of the states given the proportion of each strategy
    # returns [avgRepState1, avgRepState2, ...]
    states = [(nAllC, nAllD, popsize - nAllC - nAllD) for nAllC in range(popsize + 1) for nAllD in range(popsize - nAllC + 1)]
    avg_reps = []

    for i in range(len(states)):
        rep_state = results[1][1][i]
        arep = (rep_state[0] * states[i][0] + rep_state[1] * states[i][1] + rep_state[2] * states[i][2]) / popsize
        avg_reps.append(arep)

    return avg_reps


# --------------------------
# Parameter extraction from txt
# --------------------------

# get parameter value from parameters.txt
def get_parameter_value(filepath: str, parameter: str) -> str:
    value = ""
    with open(os.path.join(filepath, "parameters.txt")) as file:
        for line in file:
            if line.startswith(parameter):
                # extract the parameter value
                value = line.strip().split(" = ")[1]
                break
    return value


# parse parameter value that is a list of floats
def parse_float64_array(array_string: str) -> list:
    return list(ast.literal_eval(array_string))


# --------------------------
# Plot functions
# --------------------------

def generate_log_spaced_values(start_val: float, end_val: float, num_samples: int) -> list:
    if start_val <= 0:
        start_val = 1e-10  # set a small positive value instead of 0
    log_start = np.log10(start_val)
    log_end = np.log10(end_val)
    log_spaced_vals = 10 ** np.linspace(log_start, log_end, num_samples)
    return log_spaced_vals.tolist()


# --------------------------
# State and transition matrix functions
# --------------------------

def find_pos_of_state(states: list, state: tuple) -> int:
    # find the position without using the lookup table
    return states.index(state)


def pos_of_state(table: dict, state: tuple) -> int:
    return table.get(state, -1)


def create_lookup_table(states: list) -> dict:
    lookup_table = {}
    for index, state in enumerate(states):
        lookup_table[state] = index
    return lookup_table


def get_transition_matrix_statdist(transition_matrix) -> np.ndarray:
    # egttools wants the columns to sum to 1, our rows sum to 1
    transition_matrix_transp = transition_matrix.T.tocsr()
    return calculate_stationary_distribution(transition_matrix_transp)
