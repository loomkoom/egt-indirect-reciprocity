# compares coop_index with the coop_index_*.csv files, written by reference.jl
import csv
import os
import sys
import time
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(here), "src", "main_paper"))

import utils
from strategy_dynamics import coop_index

Z, Z_SAMPLE, B, MU, BETA, E = 100, 25, 2.0, 0.01, 1.0, 0.01
NORMS = {"IS": (1, 0, 1, 0), "SS": (1, 0, 1, 1), "SH": (1, 0, 0, 0), "SJ": (1, 0, 0, 1), "AG": (1, 1, 1, 1)}
AGENTS = {"FSA": (False, "G"), "G": (True, "G"), "B": (True, "B")}


def compute(row):
    norm = utils.make_social_norm_error(NORMS[row["norm"]], E)
    fixed, rep = AGENTS[row["agents"]]
    start = time.time()
    value = coop_index(norm, int(row["A"]), 2, E, E, fixed, rep, Z, Z_SAMPLE, True, B, MU, BETA)
    return value, time.time() - start


if __name__ == "__main__":
    rows = []
    for agents in AGENTS:
        with open(os.path.join(here, f"coop_index_{agents}.csv")) as file:
            rows += list(csv.DictReader(file))
    with Pool(8) as pool:
        results = pool.map(compute, rows, chunksize=1)

    for agents in AGENTS:
        diffs = [(abs(value - float(row["coop_index"])), row["norm"], row["A"]) for row, (value, _) in zip(rows, results) if row["agents"] == agents]
        print(agents, len(diffs), "values, largest difference", max(diffs))
    print("average time per value", round(sum(t for _, t in results) / len(results), 1), "s")
