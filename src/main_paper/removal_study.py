import csv
import os
import time
from multiprocessing import Pool

import removal_dynamics as removal
import utils
from mixed_dynamics import stationary_dist_strategy_mixed

foldername = "removal_study"
popsize = 100
no_AAs = (0, 0, 0)
numbers_AAs = [2, 4, 8]
stay_times = [10, 25, 50, 100, 200, 400, 1000]
after_leaving = 400
series_AAs = 8
series_stay = 100

errorAssign = 0.01
norms = {
    "Stern-Judging": utils.make_social_norm_error((1, 0, 0, 1), errorAssign),
    "Simple-Standing": utils.make_social_norm_error((1, 0, 1, 1), errorAssign),
    "Image Score": utils.make_social_norm_error((1, 0, 1, 0), errorAssign),
    "Shunning": utils.make_social_norm_error((1, 0, 0, 0), errorAssign),
}


def measurements(dist, norm, nBots, nHumans):
    cooperation = removal.coop_humans(dist, norm, nBots, nHumans)
    cooperating = removal.share_cooperating(dist, norm, nBots, nHumans)
    allC, allD, disc = removal.human_shares(dist, nBots, nHumans)
    return cooperation, cooperating, allC, allD, disc


def run_case(label, nAAs):
    print(f"Running {label}, {nAAs} Disc AAs", flush=True)
    norm = norms[label]
    nHumans = popsize - nAAs
    bots = (0, 0, nAAs)
    start = stationary_dist_strategy_mixed(
        norm, no_AAs, removal.errorAssess, removal.errorExecut, False, "G",
        nHumans, removal.pop_sample, True, removal.b, removal.mutationChance, removal.strengthOfSelection
    )
    alone = removal.transition_matrix(norm, no_AAs, nHumans)
    together = removal.transition_matrix(norm, bots, nHumans)
    baseline = (label, nHumans, *measurements(start, norm, no_AAs, nHumans))
    results = []
    series = []

    dist = removal.change_AAs(start, no_AAs, bots, nHumans)
    if nAAs == series_AAs:
        series.append((label, 0, "with AAs", *measurements(dist, norm, bots, nHumans)))

    # Keep advancing the same population with AAs for all stay times.
    for generation in range(1, max(stay_times) + 1):
        dist = removal.run_generations(dist, together, 1, popsize)
        if nAAs == series_AAs and generation <= series_stay:
            series.append((label, generation, "with AAs", *measurements(dist, norm, bots, nHumans)))
        if generation not in stay_times:
            continue

        # Follow a separate distribution after removal so dist can continue.
        case = (label, nAAs, nHumans, generation)
        results.append((*case, "before", *measurements(dist, norm, bots, nHumans)))
        after = removal.change_AAs(dist, bots, no_AAs, nHumans)
        immediate = measurements(after, norm, no_AAs, nHumans)
        results.append((*case, "after", *immediate))

        if nAAs == series_AAs and generation == series_stay:
            series.append((label, generation, "without AAs", *immediate))
            for step in range(1, after_leaving + 1):
                after = removal.run_generations(after, alone, 1, nHumans)
                values = measurements(after, norm, no_AAs, nHumans)
                series.append((label, generation + step, "without AAs", *values))
        else:
            after = removal.run_generations(after, alone, after_leaving, nHumans)
        results.append((*case, f"+{after_leaving}", *measurements(after, norm, no_AAs, nHumans)))

    return baseline, results, series


def write_csv(folder, filename, columns, rows):
    measures = ["coop_humans", "share_cooperating", "AllC", "AllD", "Disc"]
    with open(os.path.join(folder, filename), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns + measures)
        writer.writerows(rows)


def run_study():
    cases = [(label, nAAs) for label in norms for nAAs in numbers_AAs]
    with Pool(len(cases)) as pool:
        runs = pool.starmap(run_case, cases, chunksize=1)

    baselines = []
    results = []
    series = []
    for baseline, case_results, case_series in runs:
        baselines.append(baseline)
        results.extend(case_results)
        series.extend(case_series)

    folder = utils.make_plot_folder(foldername)
    utils.write_parameters_txt(os.path.join(folder, "parameters.txt"), {
        "Population with AAs": popsize,
        "Disc AAs": numbers_AAs,
        "Stay times": stay_times,
        "Generations after removal": after_leaving,
        "Series AAs": series_AAs,
        "Series stay": series_stay,
        "Imitate AAs": True,
        "errorAssign": errorAssign,
        "errorAssess": removal.errorAssess,
        "errorExecut": removal.errorExecut,
        "mutationChance": removal.mutationChance,
        "strengthOfSelection": removal.strengthOfSelection,
        "b": removal.b,
        "Population sample size": removal.pop_sample,
    })
    write_csv(folder, "baselines.csv", ["norm", "nHumans"], baselines)
    write_csv(folder, "results.csv", ["norm", "nAAs", "nHumans", "stay", "moment"], results)
    write_csv(folder, "generations.csv", ["norm", "generation", "phase"], series)


if __name__ == "__main__":
    start = time.time()
    run_study()
    print(f"{time.time() - start:.1f} seconds")
