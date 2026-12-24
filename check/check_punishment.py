# compares the python functions with punishment_points.csv and punishment_averages.csv, written by punishment_reference.jl
import csv
import os
import sys
import time
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(here), "src", "followup_paper"))

import punishment_utils as utils
from punishment_strategy import *

IS, SJ, SH, SS = [add_errors_sn(sn, 0.01, 0.01) for sn in (utils.snIS_noerrors, utils.snSJ_noerrors, utils.snSH_noerrors, utils.snSS_noerrors)]
NORMS = {"IS": (IS,) * 5, "SJ": (SJ,) * 5, "SH": (SH,) * 5, "SS": (SS,) * 5, "AG": (utils.snAG,) * 5, "AB": (utils.snAB,) * 5, "MIX": (SJ, IS, SS, SH, IS)}


def point_values(row: dict) -> dict:
    sns, tau, strat, imit, gossip = NORMS[row["norm"]], float(row["tau"]), int(row["stratAA"]), row["imitAAs"] == "true", int(row["gossip"])
    c, d = int(row["allC"]), int(row["allD"])
    k = 100 - c - d
    fractions = (c / 100, d / 100, k / 100)
    return {
        "rep": avg_rep(*fractions, tau, strat, sns, 100, gossip),
        "ag": agreement_and_disagreement(*fractions, tau, strat, sns, 100, gossip),
        "fit": all_fitness(c, d, sns, tau, strat, 100, 0.01, 3.0, gossip),
        "grad": gradient_of_selection_at_state(c, d, k, sns, tau, strat, 100, 0.01, 3.0, 0.01, gossip, imit),
        "coop": coop_at_state(c, d, k, sns, tau, strat, 100, 0.01, 3.0, 0.01, gossip, imit),
        "grad_disc_alld": grad_disc_alld(c, d, sns, tau, strat, 100, 0.01, 3.0, gossip, 0.01, imit),
    }


def average_values(row: dict) -> dict:
    popsize = int(row["popsize"])
    coop, rep, _, state, ag, _ = get_all_data(NORMS[row["norm"]], float(row["tau"]), int(row["stratAA"]), popsize, 0.01, 3.0, 1 / popsize, 0, row["imitAAs"] == "true")
    empty_all_caches()
    return {"coop": coop[0], "rep": rep[0], "nAllC": state[0], "nAllD": state[1], "nDisc": state[2], "ag": ag[0]}


def compare(filename: str, rows: list, results: list, tolerance: float) -> bool:
    worst = {}
    failed = []
    for row, values in zip(rows, results):
        for name, value in values.items():
            if name in row:
                diffs = [abs(value - float(row[name]))]
            else:
                diffs = [abs(v - float(row[f"{name}{i + 1}"])) for i, v in enumerate(value)]
            if max(diffs) >= worst.get(name, (0, None))[0]:
                worst[name] = (max(diffs), list(row.values())[:7])
            # written this way around because any comparison with nan is False
            if not all(diff <= tolerance for diff in diffs):
                failed.append((name, diffs, list(row.values())[:7]))
    print(len(rows), "rows of", filename, "compared, largest differences:")
    for name, (diff, where) in worst.items():
        print(f"  {name:15s} {diff:.1e} at {where}")
    if failed:
        print(f"  FAILED: {len(failed)} results differ by more than {tolerance} or are nan, first one: {failed[0]}")
    return not failed


if __name__ == "__main__":
    start = time.time()
    passed = True
    with Pool(8) as pool:
        for filename, function, tolerance in (("punishment_points.csv", point_values, 1e-9), ("punishment_averages.csv", average_values, 1e-5)):
            with open(os.path.join(here, filename)) as file:
                rows = list(csv.DictReader(file))
            passed = compare(filename, rows, pool.map(function, rows), tolerance) and passed
    print("done in", round(time.time() - start, 1), "s")
    if not passed:
        sys.exit(1)
