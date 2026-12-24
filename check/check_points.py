# compares the python functions with points.csv, written by reference.jl
import csv
import os
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(here), "src", "main_paper"))

import utils
from reputation_dynamics import *

Z, Z_SAMPLE, B, MU, BETA, E = 100, 25, 2.0, 0.01, 1.0, 0.01
NORMS = {"IS": (1, 0, 1, 0), "SS": (1, 0, 1, 1), "SH": (1, 0, 0, 0), "SJ": (1, 0, 0, 1), "AG": (1, 1, 1, 1)}
AGENTS = {"FSA": (False, "G"), "G": (True, "G"), "B": (True, "B")}

only_reputation = "rep" in sys.argv
if not only_reputation:
    from strategy_dynamics import *

worst = {}


def compare(name, row, value, expected):
    diff = abs(value - float(expected))
    if diff >= worst.get(name, (0, None))[0]:
        worst[name] = (diff, (row["agents"], row["norm"], row["A"], row["allC"], row["allD"]))


start = time.time()
with open(os.path.join(here, "points.csv")) as file:
    rows = list(csv.DictReader(file))
for row in rows:
    norm = utils.make_social_norm_error(NORMS[row["norm"]], E)
    fixed, rep = AGENTS[row["agents"]]
    n_c, n_d, n_aas = int(row["allC"]), int(row["allD"]), int(row["A"])
    args = (n_c, n_d, norm, n_aas, 2, E, E, fixed, rep, Z, Z_SAMPLE)

    g = get_average_rep_state(*args)
    for name, value in zip(("g_allC", "g_allD", "g_disc"), g):
        compare("reputation", row, value, row[name])
    if only_reputation:
        continue

    for name, function in (("fit_allC", avg_fitness_all_c), ("fit_allD", avg_fitness_all_d), ("fit_disc", avg_fitness_disc)):
        compare("fitness", row, function(*args, B), row[name])
    for name, function in (("DC", t_all_d_all_c), ("PC", t_disc_all_c), ("CD", t_all_c_all_d), ("PD", t_disc_all_d), ("CP", t_all_c_disc), ("DP", t_all_d_disc)):
        compare("transition", row, function(*args, True, B, MU, BETA), row[name])
    compare("gradient", row, grad_disc_alld(*args, False, B, MU, BETA), row["grad_noimit"])

print(len(rows), "states compared in", round(time.time() - start, 1), "s, largest differences:")
for name, (diff, where) in worst.items():
    print(f"{name:12s} {diff:.1e} at {where}")
