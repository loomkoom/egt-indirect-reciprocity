import os
import re
import warnings
from datetime import datetime

import numpy as np
from egttools.utils import calculate_stationary_distribution

# some of the reputation chains have states with almost 0 probability, then egttools warns
# that the system is singular and switches to its ARPACK solver
warnings.filterwarnings("ignore", message="The linear system for the stationary distribution is singular")


# add execution error to strategies
def add_exec_error(strat: tuple, errorExecut: float) -> tuple:
    return tuple((1 - 2 * errorExecut) * p + errorExecut for p in strat)


# add assignment errors to social norms
def add_sn_error(socialn: int, errorAssign: float) -> float:
    return (1 - 2 * errorAssign) * socialn + errorAssign


def make_social_norm_error(socialnorm: tuple, errorAssign: float) -> tuple:
    return (add_sn_error(socialnorm[0], errorAssign), add_sn_error(socialnorm[1], errorAssign),
            add_sn_error(socialnorm[2], errorAssign), add_sn_error(socialnorm[3], errorAssign))


# strategies, where p(G,B) = (prob of cooperating against Good, " against Bad)
# tuples instead of lists, because lru_cache can't store lists
allC = (1, 1)
allD = (0, 0)
disc = (1, 0)


def find_pos_of_state(states: list, state: tuple) -> int:
    # find the position without using the lookup table
    return states.index(state)


def create_lookup_table(states: list) -> dict:
    lookup_table = {}
    for index, state in enumerate(states):
        lookup_table[state] = index
    return lookup_table


def pos_of_state(table: dict, state: tuple) -> int:
    return table.get(state, -1)


def get_transition_matrix_statdist(transition_matrix) -> np.ndarray:
    # egttools wants the columns to sum to 1, our rows sum to 1
    transition_matrix_transp = transition_matrix.T.tocsr()
    return calculate_stationary_distribution(transition_matrix_transp)


def make_plot_folder(foldername: str = "") -> str:
    # get current date and hour
    current_date_hour = datetime.now()

    # create a formatted string for the folder name
    folder_name = current_date_hour.strftime("#%Y#%m#%d_#%H#%M") if foldername == "" else foldername

    # create the folder if it doesn't exist
    folder_path = os.path.join("Plots", folder_name)
    os.makedirs(folder_path, exist_ok=True)

    return folder_path


def write_parameters_txt(path: str, parameters: dict):
    try:
        with open(path, "w") as file:
            for param, value in parameters.items():
                print(f"{param} = {value}", file=file)
        print(f"Parameters written to {path}\n")
    except OSError as e:
        print(f"Error writing parameters: {e}\n")


def write_result_txt(path: str, population: str, result: list):
    try:
        # appends, so running a study twice in the same folder adds the lines again
        with open(path, "a") as file:
            print(f"{population} -> {result}", file=file)
    except OSError as e:
        print(f"Error writing data: {e}\n")


def prepend_diff(v: list) -> list:
    newarray = [0.0]
    for i in range(1, len(v)):
        newarray.append(v[i] - v[i - 1])
    return newarray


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


def processResults(filepath: str, population: str) -> list:
    result_arrays = []
    with open(os.path.join(filepath, "results.txt")) as file:
        for line in file:
            if line.startswith(population):
                # extract the array part from the line
                array_part = line.split(" -> ")[1]
                result_arrays.append(parse_float32_array(array_part))
    return result_arrays


def parse_float32_array(array_string: str) -> list:
    # remove the brackets, and "Float32" if the file was written by the julia code
    array_string = re.sub(r"Float32|\[|\]", "", array_string)
    # julia writes 1.0f-10 where python writes 1e-10
    return [float(x.replace("f", "e")) for x in array_string.split(",")]


def getParameterValue(filepath: str, parameter: str) -> str:
    value = ""
    with open(os.path.join(filepath, "parameters.txt")) as file:
        for line in file:
            if line.startswith(parameter):
                # extract the parameter value
                value = line.strip().split(" = ")[1]
                break
    return value


def generate_log_spaced_values(start_val: float, end_val: float, num_samples: int) -> list:
    if start_val <= 0:
        start_val = 1e-10  # set a small positive value instead of 0
    log_start = np.log10(start_val)
    log_end = np.log10(end_val)
    log_spaced_vals = 10 ** np.linspace(log_start, log_end, num_samples)
    return log_spaced_vals.tolist()
